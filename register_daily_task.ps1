# Registers the "React Radar daily" task in Windows Task Scheduler.
#
# Runs run_daily.bat every day at 20:00 local time, which schedules the next
# morning's 09:00 UTC Short. Settings:
#   - StartWhenAvailable: if the laptop was off at 20:00, it runs as soon as it
#     is back on, so a missed evening still fills the next slot.
#   - WakeToRun: wakes the laptop from sleep to run (not from shut down).
#   - Runs only while you are logged in, so no password is stored.
#
# Re-running this script replaces the task. To remove it:
#   Unregister-ScheduledTask -TaskName "React Radar daily" -Confirm:$false

$bat = Join-Path $PSScriptRoot "run_daily.bat"
$action = New-ScheduledTaskAction -Execute $bat -WorkingDirectory $PSScriptRoot
$trigger = New-ScheduledTaskTrigger -Daily -At "20:00"
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun `
    -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName "React Radar daily" -Action $action -Trigger $trigger `
    -Settings $settings -Description "React Radar: build and schedule one Short a day (daily.py)" -Force |
    Select-Object TaskName, State
