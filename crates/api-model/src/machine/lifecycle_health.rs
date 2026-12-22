/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! Lifecycle-aware health evaluation helpers for Site Explorer.

use carbide_uuid::machine::MachineId;
use chrono::{DateTime, Duration, Utc};
use config_version::ConfigVersion;
use health_report::HealthReport;

use super::nic_firmware::NicFirmwarePhase;
use super::slas::MachineSlaConfig;
use super::{
    BiosConfigState, CleanupState, ConfigureAstraState, CreateBossVolumeState,
    DecommissioningState, DeconfiguringDpuState, DeconfiguringHostState, DpfState,
    DpuDiscoveringState, DpuInitState, FactoryResetBmcState, HostPlatformConfigurationState,
    HostReprovisionState, InstallDpuOsState, InstanceState, LockdownState,
    MachineLastRebootRequested, MachineLastRebootRequestedMode, MachineState,
    MachineValidatingState, ManagedHostState, ReadyBootConfigState, ReadyBootLockdownStage,
    ReprovisionState, SecureEraseBossState, SetBootOrderState, SetSecureBootState, UefiSetupState,
    UnlockHostState, ValidationState, state_sla_at,
};
use crate::hardware_dispatch::{HardwareDispatch, HardwareDispatchOwner};

/// Upper bound on active `NicFirmwarePhase::Rebooting` alert suppression, since
/// `NicFirmwareUpdating` has `StateSla::no_sla()`.
const NIC_FIRMWARE_ACTIVE_REBOOT_MAX_WINDOW: Duration = Duration::minutes(30);

/// Whether a machine is currently inside an expected lifecycle disruption window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LifecycleDisruption {
    /// No active lifecycle disruption or recovery grace period applies.
    None,
    /// An active lifecycle operation or recovery grace period is in effect.
    Active {
        /// Earliest start timestamp across all active disruption signals.
        /// Alerts with `in_alert_since < Some(started_at)` pre-date this
        /// operation and are preserved.
        started_at: DateTime<Utc>,
    },
}

impl LifecycleDisruption {
    /// Returns the disruption start time if active.
    pub fn started_at(self) -> Option<DateTime<Utc>> {
        match self {
            Self::None => None,
            Self::Active { started_at } => Some(started_at),
        }
    }

    /// Returns whether a transient alert for `(probe_id, target)` should be
    /// suppressed. Pre-existing alerts (`in_alert_since < started_at`) are
    /// always preserved.
    pub fn should_suppress_alert(
        self,
        previous: Option<&HealthReport>,
        probe_id: &str,
        target: &str,
    ) -> bool {
        let Some(started_at) = self.started_at() else {
            return false;
        };
        !previous.is_some_and(|report| {
            report.alerts.iter().any(|alert| {
                alert.id.as_str() == probe_id
                    && alert.target.as_deref() == Some(target)
                    && alert.in_alert_since.is_some_and(|since| since < started_at)
            })
        })
    }
}

/// Optional endpoint-level reset/power timestamps from `explored_endpoints`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EndpointResetTimestamps {
    /// Timestamp of the last Redfish BMC reset issued by Site Explorer.
    pub last_redfish_bmc_reset: Option<DateTime<Utc>>,
    /// Timestamp of the last IPMI BMC reset issued by Site Explorer.
    pub last_ipmitool_bmc_reset: Option<DateTime<Utc>>,
    /// Timestamp of the last Redfish host reboot issued by Site Explorer.
    pub last_redfish_reboot: Option<DateTime<Utc>>,
    /// Timestamp of the last Redfish AC power cycle issued by Site Explorer.
    pub last_redfish_powercycle: Option<DateTime<Utc>>,
}

/// Inputs for [`evaluate_lifecycle_disruption`].
pub struct LifecycleDisruptionInput<'a> {
    /// Machine ID being evaluated.
    pub machine_id: &'a MachineId,
    /// Current persisted `ManagedHostState` of the machine.
    pub controller_state: &'a ManagedHostState,
    /// Version (including entry timestamp) of `controller_state`.
    pub controller_state_version: ConfigVersion,
    /// Immediately preceding `(state, version)` from `machine_state_history`,
    /// loaded lazily when [`needs_previous_state_for_grace`] is true.
    pub previous_state: Option<(&'a ManagedHostState, ConfigVersion)>,
    /// Most recent reboot/power request recorded on the machine.
    pub last_reboot_requested: Option<&'a MachineLastRebootRequested>,
    /// Timestamp when the machine most recently reported completing a reboot.
    pub last_reboot_time: Option<DateTime<Utc>>,
    /// Active or recently settled hardware dispatch metadata, if any.
    pub hardware_dispatch: Option<&'a HardwareDispatch>,
    /// Earliest `created_at` of any active `bmc_suppressions` row for this BMC.
    pub bmc_suppressed_since: Option<DateTime<Utc>>,
    /// Endpoint-level reset and power-cycle timestamps from `explored_endpoints`.
    pub endpoint_reset_timestamps: EndpointResetTimestamps,
    /// Configured post-operation recovery grace period (`0s` disables grace).
    pub recovery_grace_period: Duration,
    /// Evaluation timestamp.
    pub now: DateTime<Utc>,
}

/// Returns whether Site Explorer should lazily query `machine_state_history`
/// for this failing endpoint to detect a recently completed single-tick
/// lifecycle operation (such as `Maintenance::Reboot`, `RotatingBmc`, or
/// `RotatingDpuUefi`) that already returned to a steady state.
pub fn needs_previous_state_for_grace(
    controller_state: &ManagedHostState,
    controller_state_version: ConfigVersion,
    recovery_grace_period: Duration,
    now: DateTime<Utc>,
) -> bool {
    recovery_grace_period > Duration::zero()
        && is_post_completion_steady_state(controller_state)
        && within_window(
            now,
            controller_state_version.timestamp(),
            recovery_grace_period,
        )
}

/// Evaluates whether expected transient alerts (unreachable BMC or powered-off)
/// should be suppressed for this machine. Immediately returns
/// [`LifecycleDisruption::None`] on explicit failure states or when the
/// controller state exceeds its SLA.
pub fn evaluate_lifecycle_disruption(input: &LifecycleDisruptionInput<'_>) -> LifecycleDisruption {
    if is_failed_state(input.controller_state) {
        return LifecycleDisruption::None;
    }

    // Clamp `now` to at least `controller_state_version.timestamp()` so slight
    // cross-replica clock skew cannot turn a negative duration into a 24h SLA breach.
    let sla_now = input.now.max(input.controller_state_version.timestamp());
    let empty_health = HealthReport::empty(String::new());
    if state_sla_at(
        input.machine_id,
        input.controller_state,
        &input.controller_state_version,
        &empty_health,
        &MachineSlaConfig::default(),
        sla_now,
    )
    .time_in_state_above_sla
    {
        return LifecycleDisruption::None;
    }

    let grace = input.recovery_grace_period;
    let mut earliest: Option<DateTime<Utc>> = None;
    let mut record = |ts: DateTime<Utc>| {
        earliest = Some(earliest.map_or(ts, |cur| cur.min(ts)));
    };

    if let Some(ts) = input.bmc_suppressed_since {
        record(ts);
    }
    if let Some(ts) = active_state_disruption_started_at(
        input.controller_state,
        input.controller_state_version,
        grace,
        input.now,
    ) {
        record(ts);
    }

    if grace > Duration::zero() {
        if let Some((prev_state, prev_version)) = input.previous_state
            && is_post_completion_steady_state(input.controller_state)
            && within_window(input.now, input.controller_state_version.timestamp(), grace)
            && !is_failed_state(prev_state)
            && is_state_disruptive(prev_state)
        {
            record(prev_version.timestamp());
        }
        if let Some(req) = input.last_reboot_requested
            && let Some(started_at) =
                reboot_request_disruption_started_at(req, input.last_reboot_time, grace, input.now)
        {
            record(started_at);
        }
        if let Some(dispatch) = input.hardware_dispatch
            && matches!(dispatch.owner, HardwareDispatchOwner::InstanceReboot { .. })
            && within_window(
                input.now,
                dispatch.settled_at.unwrap_or(dispatch.started_at),
                grace,
            )
        {
            record(dispatch.started_at);
        }
        for ts in [
            input.endpoint_reset_timestamps.last_redfish_bmc_reset,
            input.endpoint_reset_timestamps.last_ipmitool_bmc_reset,
            input.endpoint_reset_timestamps.last_redfish_reboot,
            input.endpoint_reset_timestamps.last_redfish_powercycle,
        ]
        .into_iter()
        .flatten()
        {
            if within_window(input.now, ts, grace) {
                record(ts);
            }
        }
    }

    earliest.map_or(LifecycleDisruption::None, |started_at| {
        LifecycleDisruption::Active { started_at }
    })
}

fn within_window(now: DateTime<Utc>, anchor: DateTime<Utc>, window: Duration) -> bool {
    window > Duration::zero() && now.signed_duration_since(anchor) < window
}

fn is_post_completion_steady_state(state: &ManagedHostState) -> bool {
    matches!(
        state,
        ManagedHostState::Ready
            | ManagedHostState::Assigned {
                instance_state: InstanceState::Ready,
            }
    )
}

fn reboot_request_disruption_started_at(
    req: &MachineLastRebootRequested,
    last_reboot_time: Option<DateTime<Utc>>,
    grace: Duration,
    now: DateTime<Utc>,
) -> Option<DateTime<Utc>> {
    match req.mode {
        MachineLastRebootRequestedMode::Reboot | MachineLastRebootRequestedMode::PowerOn => {}
        MachineLastRebootRequestedMode::PowerOff
        | MachineLastRebootRequestedMode::GracefulShutdown => return None,
    }

    // Measure post-completion grace from `last_reboot_time` once the reboot
    // finishes; while in flight, bound suppression to `req.time + grace`.
    let anchor = last_reboot_time
        .filter(|&done| done >= req.time)
        .unwrap_or(req.time);
    within_window(now, anchor, grace).then_some(req.time)
}

fn active_state_disruption_started_at(
    state: &ManagedHostState,
    state_version: ConfigVersion,
    grace: Duration,
    now: DateTime<Utc>,
) -> Option<DateTime<Utc>> {
    if let ManagedHostState::NicFirmwareUpdating { operation } = state {
        return nic_firmware_disruption_started_at(&operation.phase, grace, now);
    }
    is_state_disruptive(state).then_some(state_version.timestamp())
}

fn nic_firmware_disruption_started_at(
    phase: &NicFirmwarePhase,
    grace: Duration,
    now: DateTime<Utc>,
) -> Option<DateTime<Utc>> {
    match phase {
        NicFirmwarePhase::Rebooting {
            started_at,
            last_attempt_at,
        } => {
            let anchor = last_attempt_at.unwrap_or(*started_at);
            within_window(now, anchor, NIC_FIRMWARE_ACTIVE_REBOOT_MAX_WINDOW).then_some(*started_at)
        }
        NicFirmwarePhase::Reobserving { not_before } => {
            within_window(now, *not_before, grace).then_some(*not_before)
        }
        NicFirmwarePhase::ObservingSupervisor { .. }
        | NicFirmwarePhase::Unlocking { .. }
        | NicFirmwarePhase::UpdatingFirmware { .. }
        | NicFirmwarePhase::RestoringLockdown { .. }
        | NicFirmwarePhase::Failed { .. } => None,
    }
}

fn is_failed_state(state: &ManagedHostState) -> bool {
    match state {
        ManagedHostState::Failed { .. } => true,
        ManagedHostState::BootConfiguring {
            boot_config_state, ..
        } => matches!(boot_config_state, ReadyBootConfigState::Failed { .. }),
        ManagedHostState::HostReprovision {
            reprovision_state, ..
        } => matches!(
            reprovision_state,
            HostReprovisionState::FailedFirmwareUpgrade { .. }
        ),
        ManagedHostState::NicFirmwareUpdating { operation } => {
            matches!(operation.phase, NicFirmwarePhase::Failed { .. })
        }
        ManagedHostState::DPUInit { dpu_states } => dpu_states.states.values().any(|s| {
            matches!(
                s,
                DpuInitState::InstallDpuOs {
                    substate: InstallDpuOsState::InstallationError { .. }
                }
            )
        }),
        ManagedHostState::DPUReprovision { dpu_states } => dpu_states.states.values().any(|s| {
            matches!(
                s,
                ReprovisionState::InstallDpuOs {
                    substate: InstallDpuOsState::InstallationError { .. }
                }
            )
        }),
        ManagedHostState::Assigned { instance_state } => match instance_state {
            InstanceState::Failed { .. }
            | InstanceState::HostReprovision {
                reprovision_state: HostReprovisionState::FailedFirmwareUpgrade { .. },
            } => true,
            InstanceState::DPUReprovision { dpu_states } => dpu_states.states.values().any(|s| {
                matches!(
                    s,
                    ReprovisionState::InstallDpuOs {
                        substate: InstallDpuOsState::InstallationError { .. }
                    }
                )
            }),
            _ => false,
        },
        ManagedHostState::DpuDiscoveringState { .. }
        | ManagedHostState::HostInit { .. }
        | ManagedHostState::Validation { .. }
        | ManagedHostState::Ready
        | ManagedHostState::Decommissioning { .. }
        | ManagedHostState::Reset { .. }
        | ManagedHostState::Maintenance { .. }
        | ManagedHostState::WaitingForCleanup { .. }
        | ManagedHostState::ForceDeletion
        | ManagedHostState::Created
        | ManagedHostState::ConfigureAstra { .. }
        | ManagedHostState::RotatingBmc { .. }
        | ManagedHostState::RotatingHostUefi { .. }
        | ManagedHostState::RotatingDpuUefi { .. }
        | ManagedHostState::RotatingNicLockdown
        | ManagedHostState::Measuring { .. }
        | ManagedHostState::PostAssignedMeasuring { .. }
        | ManagedHostState::PreAssignedMeasuring { .. }
        | ManagedHostState::StartAssignmentCycle
        | ManagedHostState::BomValidating { .. } => false,
    }
}

fn is_state_disruptive(state: &ManagedHostState) -> bool {
    match state {
        ManagedHostState::Maintenance { .. }
        | ManagedHostState::RotatingBmc { .. }
        | ManagedHostState::RotatingDpuUefi { .. } => true,
        ManagedHostState::ConfigureAstra {
            configure_astra_state,
        } => matches!(
            configure_astra_state,
            ConfigureAstraState::WaitingForPowercycle
        ),
        ManagedHostState::RotatingHostUefi { uefi_setup_info } => {
            is_uefi_setup_disruptive(&uefi_setup_info.uefi_setup_state)
        }
        ManagedHostState::DpuDiscoveringState { dpu_states } => dpu_states
            .states
            .values()
            .any(is_dpu_discovering_disruptive),
        ManagedHostState::DPUInit { dpu_states } => {
            dpu_states.states.values().any(is_dpu_init_disruptive)
        }
        ManagedHostState::HostInit { machine_state } => is_host_init_disruptive(machine_state),
        ManagedHostState::Validation { validation_state } => {
            is_validation_disruptive(validation_state)
        }
        ManagedHostState::Decommissioning {
            decommissioning_state,
        } => is_decommissioning_disruptive(decommissioning_state),
        ManagedHostState::BootConfiguring {
            boot_config_state, ..
        } => is_boot_configuring_disruptive(boot_config_state),
        ManagedHostState::Assigned { instance_state } => is_assigned_disruptive(instance_state),
        ManagedHostState::WaitingForCleanup { cleanup_state, .. } => {
            is_cleanup_disruptive(cleanup_state)
        }
        ManagedHostState::DPUReprovision { dpu_states } => {
            dpu_states.states.values().any(is_reprovision_disruptive)
        }
        ManagedHostState::HostReprovision {
            reprovision_state, ..
        } => is_host_reprovision_disruptive(reprovision_state),
        ManagedHostState::NicFirmwareUpdating { operation } => matches!(
            operation.phase,
            NicFirmwarePhase::Rebooting { .. } | NicFirmwarePhase::Reobserving { .. }
        ),
        ManagedHostState::Ready
        | ManagedHostState::Reset { .. }
        | ManagedHostState::ForceDeletion
        | ManagedHostState::Created
        | ManagedHostState::Failed { .. }
        | ManagedHostState::RotatingNicLockdown
        | ManagedHostState::Measuring { .. }
        | ManagedHostState::PostAssignedMeasuring { .. }
        | ManagedHostState::PreAssignedMeasuring { .. }
        | ManagedHostState::StartAssignmentCycle
        | ManagedHostState::BomValidating { .. } => false,
    }
}

fn is_unlock_reboot(state: &UnlockHostState) -> bool {
    matches!(
        state,
        UnlockHostState::RebootHost | UnlockHostState::WaitForUefiBoot
    )
}

fn is_bios_reboot(state: &BiosConfigState) -> bool {
    matches!(
        state,
        BiosConfigState::RebootHost
            | BiosConfigState::WaitForBiosJobCompletion
            | BiosConfigState::HandleBiosJobFailure { .. }
    )
}

fn is_boot_order_reboot(state: &SetBootOrderState) -> bool {
    matches!(
        state,
        SetBootOrderState::WaitForHttpBootDeviceApplied
            | SetBootOrderState::RebootHost
            | SetBootOrderState::WaitForSetBootOrderJobCompletion
            | SetBootOrderState::HandleJobFailure { .. }
    )
}

fn is_uefi_setup_disruptive(state: &UefiSetupState) -> bool {
    matches!(
        state,
        UefiSetupState::PowercycleHost | UefiSetupState::WaitForPasswordJobCompletion
    )
}

fn is_dpf_disruptive(state: &DpfState) -> bool {
    matches!(
        state,
        DpfState::Provisioning
            | DpfState::WaitingForReady { .. }
            | DpfState::HandleReboot { .. }
            | DpfState::Reprovisioning
    )
}

fn is_dpu_discovering_disruptive(state: &DpuDiscoveringState) -> bool {
    matches!(
        state,
        DpuDiscoveringState::RebootAllDPUS
            | DpuDiscoveringState::EnableSecureBoot {
                enable_secure_boot_state: SetSecureBootState::RebootDPU { .. },
                ..
            }
            | DpuDiscoveringState::DisableSecureBoot {
                disable_secure_boot_state: Some(SetSecureBootState::RebootDPU { .. }),
                ..
            }
    )
}

fn is_dpu_init_disruptive(state: &DpuInitState) -> bool {
    match state {
        DpuInitState::WaitingForPlatformPowercycle { .. }
        | DpuInitState::WaitingForPlatformPowerOff
        | DpuInitState::WaitingForUefiRestart => true,
        DpuInitState::InstallDpuOs { substate } => matches!(
            substate,
            InstallDpuOsState::InstallingBFB | InstallDpuOsState::WaitForInstallComplete { .. }
        ),
        DpuInitState::DpfStates { state } => is_dpf_disruptive(state),
        _ => false,
    }
}

fn is_host_init_disruptive(state: &MachineState) -> bool {
    match state {
        MachineState::WaitingForBiosJob { bios_config_info } => {
            is_bios_reboot(&bios_config_info.bios_config_state)
        }
        MachineState::SetBootOrder {
            set_boot_order_info: Some(info),
        } => is_boot_order_reboot(&info.set_boot_order_state),
        MachineState::UefiSetup { uefi_setup_info } => {
            is_uefi_setup_disruptive(&uefi_setup_info.uefi_setup_state)
        }
        MachineState::WaitingForLockdown { lockdown_info } => matches!(
            lockdown_info.state,
            LockdownState::TimeWaitForDPUDown | LockdownState::WaitForDPUUp
        ),
        _ => false,
    }
}

fn is_validation_disruptive(state: &ValidationState) -> bool {
    let ValidationState::MachineValidation { machine_validation } = state;
    match machine_validation {
        MachineValidatingState::RebootHost { .. } => true,
        MachineValidatingState::UnlockForBootRepair {
            unlock_host_state, ..
        } => is_unlock_reboot(unlock_host_state),
        MachineValidatingState::WaitingForBootBiosJob {
            bios_config_info, ..
        } => is_bios_reboot(&bios_config_info.bios_config_state),
        MachineValidatingState::RepairBootConfig {
            set_boot_order_info,
            ..
        } => is_boot_order_reboot(&set_boot_order_info.set_boot_order_state),
        _ => false,
    }
}

fn is_decommissioning_disruptive(state: &DecommissioningState) -> bool {
    match state {
        DecommissioningState::SuppressingSiteExplorer
        | DecommissioningState::PowerCyclingHost
        | DecommissioningState::PoweringOnHost
        | DecommissioningState::FactoryResettingBmcs { .. }
        | DecommissioningState::DeletingManagedCredentials => true,
        DecommissioningState::DeconfiguringHost {
            deconfiguring_state,
        } => matches!(
            deconfiguring_state,
            DeconfiguringHostState::RebootAfterLockdown
                | DeconfiguringHostState::RebootAfterUefiPassword { .. }
                | DeconfiguringHostState::WaitForUefiPasswordJobCompletion { .. }
        ),
        DecommissioningState::DeconfiguringDpus { dpu_states } => dpu_states.values().any(|s| {
            matches!(
                s,
                DeconfiguringDpuState::InstallingBfb
                    | DeconfiguringDpuState::WaitForInstallComplete { .. }
                    | DeconfiguringDpuState::WaitingForBootAfterBfbInstall
            )
        }),
        _ => false,
    }
}

fn is_boot_configuring_disruptive(state: &ReadyBootConfigState) -> bool {
    match state {
        ReadyBootConfigState::UnlockHost { unlock_host_state } => {
            is_unlock_reboot(unlock_host_state)
        }
        ReadyBootConfigState::WaitingForBiosJob { bios_config_info } => {
            is_bios_reboot(&bios_config_info.bios_config_state)
        }
        ReadyBootConfigState::SetBootOrder {
            set_boot_order_info,
        } => is_boot_order_reboot(&set_boot_order_info.set_boot_order_state),
        ReadyBootConfigState::RestoreFullLockdown { stage, .. } => matches!(
            stage,
            ReadyBootLockdownStage::Reboot | ReadyBootLockdownStage::WaitForUefiBoot
        ),
        _ => false,
    }
}

fn is_factory_reset_bmc_disruptive(state: &FactoryResetBmcState) -> bool {
    match state {
        FactoryResetBmcState::CheckPreconditions => false,
        FactoryResetBmcState::SuppressExploration
        | FactoryResetBmcState::ResetToDefaults
        | FactoryResetBmcState::WaitForBmc
        | FactoryResetBmcState::RestoreCredentials { .. }
        | FactoryResetBmcState::RemoveSuppression => true,
    }
}

fn is_assigned_disruptive(state: &InstanceState) -> bool {
    match state {
        InstanceState::WaitingForRebootToReady | InstanceState::WaitingForDpusToUp => true,
        InstanceState::HostPlatformConfiguration {
            platform_config_state,
        } => match platform_config_state {
            HostPlatformConfigurationState::PowerCycle { .. } => true,
            HostPlatformConfigurationState::UnlockHost { unlock_host_state } => {
                is_unlock_reboot(unlock_host_state)
            }
            HostPlatformConfigurationState::WaitingForBiosJob { bios_config_info } => {
                is_bios_reboot(&bios_config_info.bios_config_state)
            }
            HostPlatformConfigurationState::SetBootOrder {
                set_boot_order_info,
            } => is_boot_order_reboot(&set_boot_order_info.set_boot_order_state),
            HostPlatformConfigurationState::FactoryResetBmc { reset_state } => {
                is_factory_reset_bmc_disruptive(reset_state)
            }
            _ => false,
        },
        InstanceState::DPUReprovision { dpu_states } => {
            dpu_states.states.values().any(is_reprovision_disruptive)
        }
        InstanceState::HostReprovision { reprovision_state } => {
            is_host_reprovision_disruptive(reprovision_state)
        }
        _ => false,
    }
}

fn is_cleanup_disruptive(state: &CleanupState) -> bool {
    match state {
        CleanupState::SecureEraseBoss {
            secure_erase_boss_context,
        } => matches!(
            secure_erase_boss_context.secure_erase_boss_state,
            SecureEraseBossState::WaitForJobCompletion
                | SecureEraseBossState::HandleJobFailure { .. }
        ),
        CleanupState::CreateBossVolume {
            create_boss_volume_context,
        } => matches!(
            create_boss_volume_context.create_boss_volume_state,
            CreateBossVolumeState::RebootHost
                | CreateBossVolumeState::WaitForJobCompletion
                | CreateBossVolumeState::HandleJobFailure { .. }
        ),
        _ => false,
    }
}

fn is_reprovision_disruptive(state: &ReprovisionState) -> bool {
    match state {
        ReprovisionState::BmcFirmwareUpgrade { .. }
        | ReprovisionState::FirmwareUpgrade
        | ReprovisionState::WaitingForNetworkInstall
        | ReprovisionState::PoweringOffHost
        | ReprovisionState::PowerDown
        | ReprovisionState::RebootHostBmc
        | ReprovisionState::RebootHost => true,
        ReprovisionState::DpfStates { substate } => is_dpf_disruptive(substate),
        ReprovisionState::InstallDpuOs { substate } => matches!(
            substate,
            InstallDpuOsState::InstallingBFB | InstallDpuOsState::WaitForInstallComplete { .. }
        ),
        ReprovisionState::UnlockHostForBootRepair { unlock_host_state } => {
            is_unlock_reboot(unlock_host_state)
        }
        ReprovisionState::WaitingForHostBiosJob { bios_config_info } => {
            is_bios_reboot(&bios_config_info.bios_config_state)
        }
        ReprovisionState::SetHostBootOrder {
            set_boot_order_info,
        } => is_boot_order_reboot(&set_boot_order_info.set_boot_order_state),
        _ => false,
    }
}

fn is_host_reprovision_disruptive(state: &HostReprovisionState) -> bool {
    matches!(
        state,
        HostReprovisionState::InitialReset { .. }
            | HostReprovisionState::WaitingForFirmwareUpgrade { .. }
            | HostReprovisionState::ResetForNewFirmware { .. }
            | HostReprovisionState::NewFirmwareReportedWait { .. }
            | HostReprovisionState::WaitingForRackFirmwareUpgrade
            | HostReprovisionState::WaitingForScoutUpgrade { .. }
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::str::FromStr;

    use carbide_test_support::value_scenarios;
    use carbide_uuid::instance::InstanceId;
    use carbide_uuid::machine::{DpuMachineId, HostMachineId, MachineId};
    use chrono::{TimeZone, Utc};

    use super::*;
    use crate::bmc_info::BmcInfo;
    use crate::firmware::FirmwareComponentType;
    use crate::machine::nic_firmware::{
        NicFirmwareActivation, NicFirmwareExecutionOptions, NicFirmwareLockdownProgress,
        NicFirmwareOperation, NicFirmwarePurpose,
    };
    use crate::machine::{
        DpuDiscoveringStates, DpuInitStates, FailureCause, FailureDetails, FailureSource,
        MachineMaintenanceOperation, PerformPowerOperation, UefiSetupInfo,
    };

    fn test_machine_id() -> MachineId {
        MachineId::from_str("fm100htes3rn1npvbtm5qd57dkilaag7ljugl1llmm7rfuq1ov50i0rpl30").unwrap()
    }

    fn test_dpu_id() -> DpuMachineId {
        DpuMachineId::from_str("fm100dsv513202290552647851247482411555512345678901234567890")
            .unwrap()
    }

    fn fixed_now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 21, 12, 0, 0).unwrap()
    }

    fn version_at(ts: DateTime<Utc>) -> ConfigVersion {
        format!("V1-T{}", ts.timestamp_micros()).parse().unwrap()
    }

    fn base_input<'a>(
        machine_id: &'a MachineId,
        controller_state: &'a ManagedHostState,
        entered_at: DateTime<Utc>,
        now: DateTime<Utc>,
    ) -> LifecycleDisruptionInput<'a> {
        LifecycleDisruptionInput {
            machine_id,
            controller_state,
            controller_state_version: version_at(entered_at),
            previous_state: None,
            last_reboot_requested: None,
            last_reboot_time: None,
            hardware_dispatch: None,
            bmc_suppressed_since: None,
            endpoint_reset_timestamps: EndpointResetTimestamps::default(),
            recovery_grace_period: Duration::minutes(5),
            now,
        }
    }

    fn nic_firmware_state(phase: NicFirmwarePhase) -> ManagedHostState {
        ManagedHostState::NicFirmwareUpdating {
            operation: NicFirmwareOperation {
                operation_id: "nic-fw-test".into(),
                purpose: NicFirmwarePurpose::Allocation {
                    instance_id: InstanceId::new(),
                },
                targets: vec![],
                options: NicFirmwareExecutionOptions {
                    verify_image: false,
                    verify_version: false,
                    activation: NicFirmwareActivation::HostReboot,
                },
                delivery_mode: Default::default(),
                phase,
                lockdown: NicFirmwareLockdownProgress::default(),
            },
        }
    }

    #[test]
    fn managed_host_state_classification() {
        let now = fixed_now();
        let entered_at = now - Duration::minutes(1);
        let machine_id = test_machine_id();
        let dpu_id = test_dpu_id();

        value_scenarios!(
            run = |state: ManagedHostState| {
                evaluate_lifecycle_disruption(&base_input(&machine_id, &state, entered_at, now))
                    .started_at()
                    .is_some()
            };
            "non-disruptive and failed states do not suppress" {
                ManagedHostState::Ready => false,
                ManagedHostState::DpuDiscoveringState {
                    dpu_states: DpuDiscoveringStates {
                        states: HashMap::from([(dpu_id, DpuDiscoveringState::Initializing)]),
                    },
                } => false,
                ManagedHostState::DPUInit {
                    dpu_states: DpuInitStates {
                        states: HashMap::from([(dpu_id, DpuInitState::Init)]),
                    },
                } => false,
                ManagedHostState::HostInit {
                    machine_state: MachineState::WaitingForDiscovery,
                } => false,
                ManagedHostState::Assigned {
                    instance_state: InstanceState::Ready,
                } => false,
                nic_firmware_state(NicFirmwarePhase::Failed {
                    reason: "burn failed".into(),
                }) => false,
                ManagedHostState::HostReprovision {
                    reprovision_state: HostReprovisionState::FailedFirmwareUpgrade {
                        firmware_type: FirmwareComponentType::Bmc,
                        report_time: None,
                        reason: Some("timeout".into()),
                    },
                    retry_count: 0,
                } => false,
                ManagedHostState::Failed {
                    details: FailureDetails {
                        cause: FailureCause::NoError,
                        failed_at: entered_at,
                        source: FailureSource::StateMachine,
                    },
                    machine_id,
                    retry_count: 0,
                } => false,
            }
            "disruptive states suppress transient alerts" {
                ManagedHostState::DpuDiscoveringState {
                    dpu_states: DpuDiscoveringStates {
                        states: HashMap::from([(dpu_id, DpuDiscoveringState::RebootAllDPUS)]),
                    },
                } => true,
                ManagedHostState::DPUInit {
                    dpu_states: DpuInitStates {
                        states: HashMap::from([(
                            dpu_id,
                            DpuInitState::WaitingForPlatformPowercycle {
                                substate: PerformPowerOperation::Off,
                            },
                        )]),
                    },
                } => true,
                ManagedHostState::HostInit {
                    machine_state: MachineState::UefiSetup {
                        uefi_setup_info: UefiSetupInfo {
                            uefi_password_jid: None,
                            credential_version: None,
                            uefi_setup_state: UefiSetupState::PowercycleHost,
                        },
                    },
                } => true,
                ManagedHostState::Maintenance {
                    operation: MachineMaintenanceOperation::Reboot,
                    request: None,
                } => true,
                ManagedHostState::RotatingBmc {
                    retry_count: 0,
                    dpf_rotation: None,
                } => true,
                nic_firmware_state(NicFirmwarePhase::Rebooting {
                    started_at: now - Duration::minutes(2),
                    last_attempt_at: None,
                }) => true,
                ManagedHostState::HostReprovision {
                    reprovision_state: HostReprovisionState::ResetForNewFirmware {
                        final_version: "1.2.3".into(),
                        firmware_type: FirmwareComponentType::Bmc,
                        firmware_number: None,
                        power_drains_needed: None,
                        delay_until: None,
                        last_power_drain_operation: None,
                        reset_retry_count: 0,
                    },
                    retry_count: 0,
                } => true,
                ManagedHostState::Assigned {
                    instance_state: InstanceState::WaitingForRebootToReady,
                } => true,
                ManagedHostState::Decommissioning {
                    decommissioning_state: DecommissioningState::PowerCyclingHost,
                } => true,
            }
        );
    }

    #[test]
    fn stuck_state_past_sla_clears_disruption() {
        let now = fixed_now();
        let machine_id = test_machine_id();
        let maint = ManagedHostState::Maintenance {
            operation: MachineMaintenanceOperation::Reboot,
            request: None,
        };
        let recent_reboot = MachineLastRebootRequested {
            time: now - Duration::minutes(2),
            mode: MachineLastRebootRequestedMode::Reboot,
            restart_verified: None,
            verification_attempts: None,
        };
        let mut input = base_input(&machine_id, &maint, now - Duration::hours(2), now);
        input.last_reboot_requested = Some(&recent_reboot);
        input.bmc_suppressed_since = Some(now - Duration::minutes(1));
        assert_eq!(
            evaluate_lifecycle_disruption(&input),
            LifecycleDisruption::None
        );
    }

    #[test]
    fn clock_skew_ahead_of_now_does_not_trigger_sla_breach() {
        let now = fixed_now();
        let machine_id = test_machine_id();
        let maint = ManagedHostState::Maintenance {
            operation: MachineMaintenanceOperation::Reboot,
            request: None,
        };
        let skewed_entry = now + Duration::seconds(2);
        let input = base_input(&machine_id, &maint, skewed_entry, now);
        assert_eq!(
            evaluate_lifecycle_disruption(&input),
            LifecycleDisruption::Active {
                started_at: skewed_entry,
            }
        );
    }

    #[test]
    fn reboot_grace_tracks_completion_mode_and_expiry() {
        let now = fixed_now();
        let machine_id = test_machine_id();
        let ready = ManagedHostState::Ready;

        value_scenarios!(
            run = |(mode, req_age_min, done_age_min): (
                MachineLastRebootRequestedMode,
                i64,
                Option<i64>,
            )| {
                let req = MachineLastRebootRequested {
                    time: now - Duration::minutes(req_age_min),
                    mode,
                    restart_verified: None,
                    verification_attempts: None,
                };
                let mut input = base_input(&machine_id, &ready, now - Duration::hours(1), now);
                input.last_reboot_requested = Some(&req);
                input.last_reboot_time = done_age_min.map(|m| now - Duration::minutes(m));
                evaluate_lifecycle_disruption(&input).started_at()
            };
            "in-flight and post-completion reboot grace" {
                (MachineLastRebootRequestedMode::Reboot, 2, None)
                    => Some(now - Duration::minutes(2)),
                // Reboot requested 7m ago completed 2m ago: full post-completion grace applies.
                (MachineLastRebootRequestedMode::Reboot, 7, Some(2))
                    => Some(now - Duration::minutes(7)),
                (MachineLastRebootRequestedMode::PowerOn, 3, None)
                    => Some(now - Duration::minutes(3)),
            }
            "expired grace or power-off modes do not suppress" {
                (MachineLastRebootRequestedMode::Reboot, 6, None) => None,
                (MachineLastRebootRequestedMode::Reboot, 12, Some(6)) => None,
                (MachineLastRebootRequestedMode::PowerOff, 1, None) => None,
                (MachineLastRebootRequestedMode::GracefulShutdown, 1, None) => None,
            }
        );
    }

    #[test]
    fn nic_firmware_rebooting_stays_active_when_grace_is_zero() {
        let now = fixed_now();
        let machine_id = test_machine_id();
        let reboot_started = now - Duration::minutes(10);
        let rebooting = nic_firmware_state(NicFirmwarePhase::Rebooting {
            started_at: reboot_started,
            last_attempt_at: None,
        });
        let mut input = base_input(&machine_id, &rebooting, reboot_started, now);
        input.recovery_grace_period = Duration::zero();
        assert_eq!(
            evaluate_lifecycle_disruption(&input),
            LifecycleDisruption::Active {
                started_at: reboot_started,
            }
        );

        let reobserving = nic_firmware_state(NicFirmwarePhase::Reobserving {
            not_before: now - Duration::seconds(30),
        });
        let mut reobs_input = base_input(&machine_id, &reobserving, reboot_started, now);
        reobs_input.recovery_grace_period = Duration::zero();
        assert_eq!(
            evaluate_lifecycle_disruption(&reobs_input),
            LifecycleDisruption::None
        );
    }

    #[test]
    fn post_completion_grace_from_previous_disruptive_state() {
        let now = fixed_now();
        let machine_id = test_machine_id();
        let ready = ManagedHostState::Ready;
        let prev_maint = ManagedHostState::Maintenance {
            operation: MachineMaintenanceOperation::Reboot,
            request: None,
        };
        let prev_started = now - Duration::minutes(2);
        let ready_entered = now - Duration::minutes(1);

        assert!(needs_previous_state_for_grace(
            &ready,
            version_at(ready_entered),
            Duration::minutes(5),
            now,
        ));
        assert!(!needs_previous_state_for_grace(
            &ready,
            version_at(now - Duration::minutes(6)),
            Duration::minutes(5),
            now,
        ));

        let mut input = base_input(&machine_id, &ready, ready_entered, now);
        input.previous_state = Some((&prev_maint, version_at(prev_started)));
        assert_eq!(
            evaluate_lifecycle_disruption(&input),
            LifecycleDisruption::Active {
                started_at: prev_started,
            }
        );

        // Once Ready has persisted beyond grace, previous state no longer suppresses.
        let mut expired = base_input(&machine_id, &ready, now - Duration::minutes(6), now);
        expired.previous_state = Some((&prev_maint, version_at(now - Duration::minutes(7))));
        assert_eq!(
            evaluate_lifecycle_disruption(&expired),
            LifecycleDisruption::None
        );
    }

    #[test]
    fn overlapping_signals_report_earliest_start_time() {
        let now = fixed_now();
        let machine_id = test_machine_id();
        let host_id = HostMachineId::try_from(machine_id).unwrap();
        let ready = ManagedHostState::Ready;

        let dispatch_started = now - Duration::minutes(4);
        let dispatch = HardwareDispatch {
            token: uuid::Uuid::new_v4(),
            owner: HardwareDispatchOwner::InstanceReboot {
                machine_id: host_id,
                instance_id: InstanceId::new(),
                bmc: BmcInfo::default(),
                first_attempt_at: None,
                last_attempt_at: Some(dispatch_started),
                reconcile_after: None,
            },
            started_at: dispatch_started,
            settled_at: Some(now - Duration::minutes(2)),
        };
        let reset_ts = now - Duration::minutes(1);
        let suppressed_ts = now - Duration::minutes(3);

        let mut input = base_input(&machine_id, &ready, now - Duration::hours(1), now);
        input.hardware_dispatch = Some(&dispatch);
        input.bmc_suppressed_since = Some(suppressed_ts);
        input.endpoint_reset_timestamps.last_redfish_bmc_reset = Some(reset_ts);
        assert_eq!(
            evaluate_lifecycle_disruption(&input),
            LifecycleDisruption::Active {
                started_at: dispatch_started,
            }
        );
    }

    #[test]
    fn preexisting_alert_preservation_boundaries() {
        let started = fixed_now() - Duration::minutes(2);
        let active = LifecycleDisruption::Active {
            started_at: started,
        };

        let report_with = |probe: &str, in_alert_since: Option<DateTime<Utc>>| {
            let mut prev = HealthReport::empty(HealthReport::SITE_EXPLORER_SOURCE.to_string());
            prev.alerts.push(health_report::HealthProbeAlert {
                id: probe.parse().unwrap(),
                target: Some("10.0.0.1".to_string()),
                in_alert_since,
                message: "failed".to_string(),
                tenant_message: None,
                classifications: vec![],
            });
            prev
        };

        value_scenarios!(
            run = |(disruption, prev, probe): (
                LifecycleDisruption,
                Option<HealthReport>,
                &str,
            )| {
                disruption.should_suppress_alert(prev.as_ref(), probe, "10.0.0.1")
            };
            "inactive disruption or pre-existing alert (< started_at) does not suppress" {
                (LifecycleDisruption::None, None, "BmcExplorationFailure") => false,
                (
                    active,
                    Some(report_with("BmcExplorationFailure", Some(started - Duration::seconds(1)))),
                    "BmcExplorationFailure",
                ) => false,
            }
            "new, simultaneous, untimed, or different-probe alerts are suppressed" {
                (active, None, "BmcExplorationFailure") => true,
                (
                    active,
                    Some(report_with("BmcExplorationFailure", Some(started))),
                    "BmcExplorationFailure",
                ) => true,
                (
                    active,
                    Some(report_with("BmcExplorationFailure", Some(started + Duration::seconds(10)))),
                    "BmcExplorationFailure",
                ) => true,
                (
                    active,
                    Some(report_with("BmcExplorationFailure", None)),
                    "BmcExplorationFailure",
                ) => true,
                (
                    active,
                    Some(report_with("BmcExplorationFailure", Some(started - Duration::seconds(30)))),
                    "PoweredOff",
                ) => true,
            }
        );
    }
}
