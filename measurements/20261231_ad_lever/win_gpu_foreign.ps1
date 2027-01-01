# Windows-side GPU users EXCLUDING the WSL2 VM, for a gate run from inside WSL.
#
# Why exclude vmwp: on this box WDDM maps the WSL2 paravirtual GPU onto the Hyper-V worker
# process (vmwp), so a plain sum sees our own CUDA work and every other WSL job -- the same
# self-match problem nvidia-smi has. nvidia-smi already covers the WSL side. What it CANNOT
# see is a Windows-side user (a browser compositing or decoding video, a game): not
# "reports it idle", invisible. That is what this reports.
#
# Four ways a check like this silently reads QUIET on a busy card, all found by running it:
#   1. Get-Counter's FIRST sample on a rate counter is an artifact (77.81% measured on a
#      verified-idle card, samples 2-5 at 0.47-0.67%). Take Samples+1 and drop the first.
#   2. The wildcard query THROWS on instances carrying invalid data. Needs
#      -ErrorAction SilentlyContinue plus a $_.Status -eq 0 filter; with the filter and no
#      SilentlyContinue it throws, with SilentlyContinue and no filter the sum is bogus.
#   3. A short probe can land wholly inside a cycling job's host-work gap. Measured
#      2026-12-31: a 7-second probe returned a confident QUIET at peak 0.29 while samples
#      two minutes later read 96-100% on every one. Hence Probes >= 2, spaced by Gap.
#   4. A 3d-only filter is blind to the COPY engine. Measured by a peer session: 0.45 on
#      3d while a broadened gate read 12.32 on copy. Streaming work contends on copy, and
#      stage 1 transfers a batch per iteration, so every engine type is aggregated here and
#      the busiest one decides. `compute` reads 0.00 even under load on this box.
#
# Instance names are lowercase engtype_3d etc.; counter PATHS match case-insensitively but
# -like and -cmatch do not, so the regex below is explicit about case.
#
# Exit 0 = quiet, 1 = busy, 2 = probe failed. NEVER treat 2 as quiet.
param([int]$Samples = 30, [int]$Probes = 2, [int]$Gap = 15, [double]$Threshold = 5.0)

if ((Get-Counter -ListSet "GPU Engine" -ErrorAction SilentlyContinue) -eq $null) {
  Write-Output "PROBE_FAILED counter-set-missing"; exit 2
}

$names = @{}
function PidName([int]$procId) {
  if (-not $names.ContainsKey($procId)) {
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    $names[$procId] = if ($p) { $p.ProcessName } else { "gone" }
  }
  return $names[$procId]
}

$worst = 0.0; $worstType = ""; $worstWho = ""
for ($probe = 1; $probe -le $Probes; $probe++) {
  if ($probe -gt 1) { Start-Sleep -Seconds $Gap }
  $r = Get-Counter "\GPU Engine(*)\Utilization Percentage" `
       -SampleInterval 1 -MaxSamples ($Samples + 1) -ErrorAction SilentlyContinue
  if ($r -eq $null -or @($r).Count -lt ($Samples + 1)) {
    Write-Output "PROBE_FAILED short-read probe=$probe got=$(@($r).Count) want=$($Samples + 1)"; exit 2
  }
  $bad = 0
  foreach ($s in @($r)[1..$Samples]) {
    $v = @($s.CounterSamples | Where-Object { $_.Status -eq 0 })
    if ($v.Count -eq 0) { $bad++; continue }
    $byType = @{}; $whoByType = @{}
    foreach ($cs in $v) {
      if ($cs.CookedValue -le 0) { continue }
      if ($cs.InstanceName -notmatch '(?i)^pid_(\d+)_.*_engtype_(.+)$') { continue }
      $procId = [int]$Matches[1]; $engine = $Matches[2]
      $nm = PidName $procId
      # vmwp is the WSL2 VM (our own side, which nvidia-smi already covers). System is the
      # NT kernel: measured 1.0-4.9% on the copy engine with occasional 5.85% peaks, present
      # exactly when vmwp is NOT running, so it is ordinary OS DMA and not a competing app.
      # A real Windows-side user (browser, game, video decode) is attributed to its own pid.
      if ($nm -eq 'vmwp' -or $nm -eq 'System' -or $nm -eq 'Idle') { continue }
      if (-not $byType.ContainsKey($engine)) { $byType[$engine] = 0.0; $whoByType[$engine] = "" }
      $byType[$engine] += $cs.CookedValue
      if ($cs.CookedValue -ge 1.0) { $whoByType[$engine] += ("{0}({1:N0}%) " -f $nm, $cs.CookedValue) }
    }
    foreach ($engine in $byType.Keys) {
      if ($byType[$engine] -gt $worst) {
        $worst = $byType[$engine]; $worstType = $engine; $worstWho = $whoByType[$engine]
      }
    }
  }
  if ($bad -gt 0) { Write-Output "PROBE_FAILED no-valid-samples-in $bad of $Samples (probe $probe)"; exit 2 }
  if ($worst -gt $Threshold) {
    Write-Output ("BUSY peak_nonwsl={0:N2} engine={1} thr={2:N2} probe={3} {4}" -f `
                  $worst, $worstType, $Threshold, $probe, $worstWho); exit 1
  }
}
Write-Output ("QUIET peak_nonwsl={0:N2} engine={1} over {2}x{3}s" -f `
              $worst, $(if ($worstType) { $worstType } else { "none" }), $Probes, $Samples); exit 0
