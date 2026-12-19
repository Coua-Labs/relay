# Windows PowerShell 5.1+, no Python installation or repository checkout required.
[CmdletBinding()]
param(
    [string]$InviteFile,
    [string]$Cache = "$env:LOCALAPPDATA\Relay\cache",
    [string]$Preload,
    [switch]$LocalTest,
    [string]$WorkerUrl,
    [switch]$PrepareOnly,
    [switch]$Stop,
    [ValidatePattern('^[A-Za-z][A-Za-z0-9_-]{0,31}$')][string]$StopRole = 'guest'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'Continue'
$controlDir = "$env:LOCALAPPDATA\Relay\control"
New-Item -ItemType Directory -Force -Path $controlDir | Out-Null
if ($Stop) {
    [IO.File]::WriteAllText((Join-Path $controlDir "$StopRole.stop"), 'stop')
    $owned = @(& docker ps -q --filter 'label=se315.launcher=true' --filter "label=se315.role=$StopRole" 2>$null)
    foreach ($id in $owned) { & docker stop --timeout 2 $id 2>$null | Out-Null }
    Write-Host 'Relay stopped. Verified files and existing Docker data are retained.'
    exit 0
}
Add-Type -AssemblyName System.Net.Http
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$utf8 = New-Object Text.UTF8Encoding($false)
$client = $null; $envFile = $null; $container = $null; $record = $null; $role = 'guest'
$token = ''; $url = ''; $stopFile = ''; $exitCode = 0
$clock = [Diagnostics.Stopwatch]::StartNew()
$promptSeconds = 0.0
$attempt = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,8)

function Docker([string[]]$Arguments, [switch]$AllowFailure) {
    $ErrorActionPreference = 'Continue'
    $output = @(& docker.exe @Arguments 2>&1)
    $code = $LASTEXITCODE
    $text = ($output | ForEach-Object { "$_" }) -join "`n"
    if ($code -ne 0 -and -not $AllowFailure) {
        [IO.File]::WriteAllText((Join-Path $controlDir 'docker-last-error.txt'), (($Arguments | ConvertTo-Json -Compress)+"`n"+$text))
        throw "DOCKER_FAILED: Docker exited $code. Start Docker Desktop with Linux/WSL2 containers; retry. GPU failures need a current NVIDIA driver and WSL update."
    }
    return @{ Code = $code; Text = $text }
}
function Check-Stop {
    if ($stopFile -and (Test-Path -LiteralPath $stopFile)) { throw 'OWNER_STOP: stop requested' }
}
function Send([string]$Route, [byte[]]$Body = $null, [string]$File = '') {
    Check-Stop
    $method = [Net.Http.HttpMethod]::Get
    if ($null -ne $Body) { $method = [Net.Http.HttpMethod]::Post }
    $request = New-Object Net.Http.HttpRequestMessage($method, ($url + $Route))
    $request.Headers.Authorization = New-Object Net.Http.Headers.AuthenticationHeaderValue('Bearer', $token)
    if ($null -ne $Body) { $request.Content = New-Object Net.Http.ByteArrayContent(,$Body) }
    $response = $null
    try {
        $task = $client.SendAsync($request, [Net.Http.HttpCompletionOption]::ResponseHeadersRead)
        while (-not $task.Wait(200)) { Check-Stop }
        $response = $task.GetAwaiter().GetResult()
        $code = [int]$response.StatusCode
        if ($code -ne 200) {
            if ($code -eq 401) { throw 'INVITE_REJECTED: ask the host for a current invite; do not edit its token.' }
            if ($code -eq 403) { throw 'ACCESS_DENIED: host must check guest role, device sharing and TCP 443 policy.' }
            throw "HTTP_FAILED: host returned HTTP $code. Ask the host to check the session service."
        }
        if (-not $File) {
            $data = $response.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult()
            return ,$data
        }
        $inputStream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
        $outputStream = [IO.File]::Open($File, [IO.FileMode]::Create, [IO.FileAccess]::Write)
        try {
            $buffer = New-Object byte[] (1024 * 1024); $received = 0L
            $length = $response.Content.Headers.ContentLength
            while ($true) {
                $readTask = $inputStream.ReadAsync($buffer, 0, $buffer.Length)
                while (-not $readTask.Wait(200)) { Check-Stop }
                $n = $readTask.GetAwaiter().GetResult()
                if ($n -eq 0) { break }
                $outputStream.Write($buffer, 0, $n); $received += $n
                if ($length -gt 0) { Write-Progress -Activity 'Downloading verified session files' -Status "$received / $length bytes" -PercentComplete ([int](100 * $received / $length)) }
            }
        } finally { $outputStream.Dispose(); $inputStream.Dispose(); Write-Progress -Activity 'Downloading verified session files' -Completed }
    } finally { if ($response) { $response.Dispose() }; $request.Dispose() }
}
function Json-Request([string]$Route, $Value = $null) {
    $body = $null
    if ($null -ne $Value) { $body = $utf8.GetBytes(($Value | ConvertTo-Json -Depth 12 -Compress)) }
    $bytes = Send $Route $body
    $record.control_download_bytes += $bytes.Length
    if ($body) { $record.control_upload_bytes += $body.Length }
    return ($utf8.GetString($bytes) | ConvertFrom-Json)
}
function Phase([string]$Name) {
    Write-Host "[$Name]"
    if ($record) {
        $record.phase = $Name
        $value = @{ phase=$Name; gpu_name=$record.gpu_name; driver=$record.driver; free_vram_mib=$record.free_vram_mib;
            image_id=$record.image_id; precision='fp32'; microbatch=1; cache_condition=$record.cache_condition;
            ready_seconds=$record.ready_seconds; static_bytes=$record.network_content_bytes }
        Json-Request '/client' $value | Out-Null
    }
}
function Hash([string]$Path) { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Ensure-File($Item) {
    $relative = [string]$Item.path
    if ($relative -match '(^/|\\|:|(^|/)\.\.(/|$))') { throw 'UNSAFE_MANIFEST: invalid cache path.' }
    $dest = Join-Path $Cache ($relative.Replace('/', [IO.Path]::DirectorySeparatorChar))
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    $timer = [Diagnostics.Stopwatch]::StartNew(); $source = 'cache'
    $valid = (Test-Path -LiteralPath $dest -PathType Leaf) -and ((Get-Item -LiteralPath $dest).Length -eq $Item.bytes)
    if ($valid) { Write-Host "Verifying $relative"; $valid = (Hash $dest) -eq $Item.sha256 }
    if (-not $valid) {
        $tmp = "$dest.tmp"; $local = ''
        if ($Preload) { $local = Join-Path $Preload $relative }
        if ((Test-Path -LiteralPath $tmp -PathType Leaf) -and ((Get-Item -LiteralPath $tmp).Length -eq $Item.bytes) -and ((Hash $tmp) -eq $Item.sha256)) {
            Write-Host "Reusing verified completed download: $relative"
            $source = 'staged'
        } elseif ($local -and (Test-Path -LiteralPath $local -PathType Leaf) -and ((Get-Item -LiteralPath $local).Length -eq $Item.bytes) -and ((Hash $local) -eq $Item.sha256)) {
            Write-Host "Copying verified USB/LAN file: $relative"
            Copy-Item -LiteralPath $local -Destination $tmp -Force
            $source = 'preloaded'; $record.preloaded_bytes[$Item.kind] += [long]$Item.bytes
        } else {
            Write-Host "Downloading $relative ($($Item.bytes) bytes)"
            Send ('/artifact/' + $relative) $null $tmp | Out-Null
            $source = 'network'; $record.network_content_bytes[$Item.kind] += [long]$Item.bytes
        }
        if (((Get-Item -LiteralPath $tmp).Length -ne $Item.bytes) -or ((Hash $tmp) -ne $Item.sha256)) {
            Remove-Item -LiteralPath $tmp -Force
            throw 'CHECKSUM_FAILED: file was not added to cache. Retry the same invite; host must recheck its asset if repeated.'
        }
        if (Test-Path -LiteralPath $dest) { [IO.File]::Replace($tmp, $dest, [NullString]::Value) }
        else { [IO.File]::Move($tmp, $dest) }
    }
    $record.artifacts += @{ path=$relative; source=$source; bytes=[long]$Item.bytes; seconds=$timer.Elapsed.TotalSeconds }
    return $dest
}
try {
    if ($InviteFile) { $inviteText = [IO.File]::ReadAllText((Resolve-Path -LiteralPath $InviteFile)).Trim() }
    else {
        $secure = Read-Host 'Paste the private Relay invite (hidden)' -AsSecureString
        $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
        try { $inviteText = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr).Trim() }
        finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
    }
    if (-not $InviteFile) { $promptSeconds = $clock.Elapsed.TotalSeconds }
    $clock.Restart()
    if (-not ($inviteText.StartsWith('relay:') -or $inviteText.StartsWith('se315:'))) { throw 'BAD_INVITE: paste the complete invite supplied privately by the host.' }
    $encoded = $inviteText.Substring(6).Replace('-', '+').Replace('_', '/')
    $encoded += '=' * ((4 - $encoded.Length % 4) % 4)
    $invite = $utf8.GetString([Convert]::FromBase64String($encoded)) | ConvertFrom-Json
    $url = ([string]$invite.url).TrimEnd('/'); $token = [string]$invite.token; $role = [string]$invite.role
    if ($role -notmatch '^[A-Za-z][A-Za-z0-9_-]{0,31}$' -or $token -notmatch '^[A-Za-z0-9_-]{32,}$') { throw 'BAD_INVITE: invalid role or token.' }
    $uri = [Uri]$url
    if ($uri.Scheme -ne 'https' -and -not ($LocalTest -and $uri.Scheme -eq 'http' -and $uri.Host -in @('127.0.0.1','localhost'))) { throw 'HTTPS_REQUIRED: use the private Tailscale HTTPS invite.' }
    if ($uri.UserInfo -or $uri.Query -or $uri.Fragment -or $uri.AbsolutePath -ne '/') { throw 'BAD_INVITE: expected a service origin without a path or query.' }
    $stopFile = Join-Path $controlDir "$role.stop"
    if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile -Force }
    Write-Host '[preflight] Checking GPU, Docker, network and disk before large downloads.'
    if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) { throw 'GPU_MISSING: install the current NVIDIA Windows driver, restart, and retry.' }
    if (-not (Get-Command docker.exe -ErrorAction SilentlyContinue)) { throw 'DOCKER_MISSING: install Docker Desktop, select Linux/WSL2 containers and start its engine.' }
    $smi = @(& nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader,nounits 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $smi.Count) { throw 'GPU_MISSING: install the current NVIDIA Windows driver, restart, and retry.' }
    $gpu = ([string]$smi[0]).Split(',') | ForEach-Object { $_.Trim() }
    Write-Host "GPU 0: $($gpu[0]); $($gpu[2]) MiB free; driver $($gpu[3])"
    if ([version]$gpu[3] -lt [version]'572.61') { throw 'DRIVER_OLD: install the current NVIDIA driver (pilot policy: 572.61 or newer), then restart.' }
    if ([long]$gpu[2] -lt 3072) { throw 'VRAM_LOW: free at least 3 GiB on GPU 0 by closing GPU apps; CUDA smoke remains the final memory check.' }
    $info = (Docker @('info','--format','{{json .}}')).Text | ConvertFrom-Json
    if ($info.OSType -ne 'linux' -or $info.Architecture -notin @('x86_64','amd64')) { throw 'DOCKER_PLATFORM: select Linux containers and the WSL2 backend in Docker Desktop.' }
    if ($info.KernelVersion -notmatch 'microsoft.*WSL2') { throw 'DOCKER_BACKEND: select the WSL2 backend in Docker Desktop, update WSL and restart its engine.' }
    if (-not $LocalTest) {
        $ts = 'C:\Program Files\Tailscale\tailscale.exe'
        if (-not (Test-Path -LiteralPath $ts)) { throw 'TAILSCALE_MISSING: install Tailscale and sign in; accept the host device share before retrying.' }
        $tsState = (& $ts status --json 2>$null) | ConvertFrom-Json
        if ($tsState.BackendState -ne 'Running') { throw 'TAILSCALE_LOGIN: sign in using the Tailscale tray app and accept the host device share.' }
    }
    $Cache = [IO.Path]::GetFullPath($Cache)
    New-Item -ItemType Directory -Force -Path $Cache | Out-Null
    if (-not $Preload -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'preload'))) { $Preload = Join-Path $PSScriptRoot 'preload' }
    $handler = New-Object Net.Http.HttpClientHandler; $handler.UseProxy = $false
    $client = New-Object Net.Http.HttpClient($handler); $client.Timeout = [TimeSpan]::FromMinutes(20)
    $record = @{ phase='preflight'; gpu_name=$gpu[0]; driver=$gpu[3]; free_vram_mib=[long]$gpu[2]; role=$role;
        topology='not yet independently verified'; ready_seconds=$null; image_id=''; cache_condition='partly cached'; artifacts=@();
        network_content_bytes=@{image=0L;model=0L;tokenizer=0L;dataset=0L;metadata=0L};
        preloaded_bytes=@{image=0L;model=0L;tokenizer=0L;dataset=0L;metadata=0L};
        control_upload_bytes=0L;control_download_bytes=0L;probes=@(); first_commit_seconds=$null }
    $record.invite_prompt_seconds = $promptSeconds
    $record.attempt = $attempt
    $record.launcher_sha256 = Hash $PSCommandPath
    $record.invite_supplied_automatically = [bool]$InviteFile
    $record.prerequisite_hands_on_seconds = $null
    if ($LocalTest) { $record.topology='one-host rehearsal; no WAN' }
    else {
        $routeText = (& $ts ping --c=3 --until-direct=false $uri.Host 2>&1) -join "`n"
        $route = 'unresolved'
        if ($routeText -match 'via DERP|via peer-relay') { $route='relayed' }
        elseif ($routeText -match 'via [0-9\[]') { $route='direct' }
        $record.route = @{observed=$route;latency_ms=@([regex]::Matches($routeText,'\bin ([0-9.]+)ms') | ForEach-Object {$_.Groups[1].Value})}
    }
    $manifest = Json-Request '/manifest'
    if ($manifest.job -ne $invite.job -or $manifest.image.id -ne $invite.image_id -or $manifest.image.id -notmatch '^sha256:[0-9a-f]{64}$' -or $manifest.image.platform -ne 'linux/amd64') { throw 'IDENTITY_MISMATCH: ask the host for an invite for the verified image and job.' }
    $record.job = $manifest.job; $record.image_id = $manifest.image.id
    if ($manifest.training.precision -ne 'fp32' -or $manifest.training.microbatch -ne 1 -or $manifest.training.global_batch -notin @(8,32,64)) { throw 'PRESET_MISMATCH: host must restore FP32, microbatch 1 and global batch 8/32/64.' }
    $initialStatus = Json-Request '/status'
    if ($initialStatus.step -ge $manifest.training.max_steps) { throw 'JOB_COMPLETE: host must create a fresh job or extend this bounded job before joining.' }
    $imageCheck = Docker @('image','inspect',$manifest.image.id) -AllowFailure
    $record.image_already_loaded = $imageCheck.Code -eq 0
    $record.image_load_seconds = 0.0
    $required = 4GB + [long](($manifest.files | Measure-Object -Property bytes -Sum).Sum)
    if ($imageCheck.Code -ne 0) { $required = 20GB }
    $cacheDrive = New-Object IO.DriveInfo([IO.Path]::GetPathRoot($Cache))
    $systemDrive = New-Object IO.DriveInfo($env:SystemDrive)
    if ($cacheDrive.AvailableFreeSpace -lt $required -or ($imageCheck.Code -ne 0 -and $systemDrive.AvailableFreeSpace -lt 20GB)) { throw 'DISK_LOW: free 20 GiB on the cache and Docker data drives for a new image (5 GiB for an already loaded image). Never clear existing Docker data for this test.' }
    $record.static_manifest_bytes = [long]$manifest.image.archive_bytes + [long](($manifest.files | Measure-Object -Property bytes -Sum).Sum)
    Write-Host ('Connectivity passed. Manifest static content: {0:N0} bytes; authorized input examples are separate. Disk has {1:N1} GiB free.' -f $record.static_manifest_bytes,($cacheDrive.AvailableFreeSpace / 1GB))
    Phase 'preflight'
    $probe = New-Object byte[] 1094464
    $sha = [Security.Cryptography.SHA256]::Create()
    $expectedHash = ([BitConverter]::ToString($sha.ComputeHash($probe))).Replace('-','').ToLowerInvariant(); $sha.Dispose()
    for ($i=0; $i -lt 3; $i++) {
        $t = [Diagnostics.Stopwatch]::StartNew(); $download = Send '/probe'
        $seconds = $t.Elapsed.TotalSeconds
        if ($download.Length -ne $probe.Length) { throw 'PROBE_FAILED: ask host to check the artifact route.' }
        $record.probes += @{direction='download'; bytes=$download.Length; seconds=$seconds; payload_bytes_per_second=$download.Length/$seconds}
        $t.Restart(); $replyBytes = Send '/probe' $probe; $reply = ($utf8.GetString($replyBytes) | ConvertFrom-Json); $seconds = $t.Elapsed.TotalSeconds
        $record.control_download_bytes += $replyBytes.Length
        if ($reply.bytes -ne $probe.Length -or $reply.sha256 -ne $expectedHash) { throw 'PROBE_FAILED: host received a different payload.' }
        $record.probes += @{direction='upload'; bytes=$probe.Length; seconds=$seconds; payload_bytes_per_second=$probe.Length/$seconds}
    }
    Phase 'downloading'
    if ($imageCheck.Code -ne 0) {
        $archive = Ensure-File @{path='worker.tar.gz';sha256=$manifest.image.archive_sha256;bytes=$manifest.image.archive_bytes;kind='image'}
        Write-Host 'Loading the verified image; this can take several unattended minutes.'
        $loadTimer = [Diagnostics.Stopwatch]::StartNew()
        Docker @('image','load','--input',$archive) | Out-Null
        $record.image_load_seconds = $loadTimer.Elapsed.TotalSeconds
    }
    $actual = @((Docker @('image','inspect',$manifest.image.id)).Text | ConvertFrom-Json)[0]
    if ($actual.Id -ne $manifest.image.id -or ($actual.Os+'/'+$actual.Architecture) -ne 'linux/amd64') { throw 'IMAGE_MISMATCH: do not train; ask host to verify the archive and full Docker image ID.' }
    $record.actual_image_id = $actual.Id
    $envFile = Join-Path $controlDir ($manifest.job+'-'+$role+'.env')
    if (-not $WorkerUrl) { $WorkerUrl = $url }
    [IO.File]::WriteAllText($envFile, "PILOT_TOKEN=$token`nPILOT_URL=$WorkerUrl`nPILOT_ROLE=$role`nPILOT_LOG=/cache/p3-worker-$($manifest.job)-$role.jsonl`n", $utf8)
    $container = 'se315-p3-'+$manifest.job.Substring(0,8)+'-'+$role
    $base = @('run','--rm','--name',$container,'--label','se315.launcher=true','--label',"se315.role=$role",'--gpus','all','--env-file',$envFile,'--mount',"type=bind,source=$Cache,target=/cache",'--shm-size','1g')
    $connectCode = "import os,urllib.request,json; r=urllib.request.Request(os.environ['PILOT_URL']+'/manifest',headers={'Authorization':'Bearer '+os.environ['PILOT_TOKEN']}); d=json.load(urllib.request.urlopen(r,timeout=30)); assert d['job']=='$($manifest.job)'; print('Container route authenticated')"
    Docker ($base + @($manifest.image.id,'python','-c',$connectCode)) | Out-Null
    foreach ($item in $manifest.files) { Ensure-File $item | Out-Null }
    if (($record.preloaded_bytes.Values | Measure-Object -Sum).Sum -gt 0) { $record.cache_condition='preloaded' }
    elseif (($record.network_content_bytes.Values | Measure-Object -Sum).Sum -eq 0 -and $record.image_already_loaded -and @($record.artifacts | Where-Object source -ne 'cache').Count -eq 0) { $record.cache_condition='warm' }
    elseif ($record.network_content_bytes.image -gt 0 -and ($record.artifacts | Where-Object source -eq 'cache').Count -eq 0) { $record.cache_condition='cold' }
    Phase 'verifying'
    Write-Host 'Running FP32 CUDA forward/backward, microbatch 1, in the exact image.'
    if ($manifest.schema -ge 2) {
        $smokeCode = "import os,worker,json; d=worker.run(os.environ['PILOT_URL'],'/cache',os.environ['PILOT_ROLE'],os.environ['PILOT_TOKEN'],'cuda',os.environ['PILOT_LOG'],smoke_only=True); json.dump(d,open('/cache/p3-smoke-$($manifest.job)-$role-$attempt.json','w'))"
        Docker ($base + @($manifest.image.id,'python','-c',$smokeCode)) | Out-Null
        $dynamicSmoke = [IO.File]::ReadAllText((Join-Path $Cache "p3-smoke-$($manifest.job)-$role-$attempt.json")) | ConvertFrom-Json
        $record.dynamic_preflight_input_bytes = $dynamicSmoke.data_transfer_bytes
    } else {
        Docker ($base + @($manifest.image.id,'python','checks.py','smoke','--cache','/cache','--workload','qwen','--precision','fp32','--role',$role,'--output',"/cache/p3-smoke-$($manifest.job)-$role-$attempt.json")) | Out-Null
    }
    $record.ready_seconds = $clock.Elapsed.TotalSeconds
    Phase 'Ready'
    $recordPath = Join-Path $Cache ('p3-join-'+$manifest.job+'-'+$role+'-'+$attempt+'.json')
    [IO.File]::WriteAllText($recordPath, ($record | ConvertTo-Json -Depth 16), $utf8)
    Write-Host 'Ready. You may step away. Stop.cmd or Ctrl+C leaves; caches are kept.'
    if (-not $PrepareOnly) {
        $initial = Json-Request '/status'; $initialStep = $initial.step; $seenStep = $initialStep
        $code = "import os,worker; worker.run(os.environ['PILOT_URL'],'/cache',os.environ['PILOT_ROLE'],os.environ['PILOT_TOKEN'],'cuda',os.environ['PILOT_LOG'])"
        $detached = @('run','-d') + $base[2..($base.Length-1)]
        Docker ($detached + @($manifest.image.id,'python','-c',$code)) | Out-Null
        Phase 'running'
        while ($true) {
            Check-Stop
            $state = Docker @('inspect','--format','{{.State.Running}} {{.State.ExitCode}}',$container) -AllowFailure
            try {
                $status = Json-Request '/status'
                if ($status.step -gt $seenStep) {
                    Write-Host "Committed through step $($status.step-1), version $($status.version)."
                    $seenStep = $status.step
                    if ($null -eq $record.first_commit_seconds -and $status.step -gt $initialStep) { $record.first_commit_seconds = $clock.Elapsed.TotalSeconds }
                }
                if ($state.Code -ne 0 -or $state.Text.StartsWith('false')) { break }
                Json-Request '/client' @{phase='running';image_id=$manifest.image.id} | Out-Null
            } catch { if ($state.Code -ne 0 -or $state.Text.StartsWith('false')) { throw }; Write-Host 'Host unavailable; waiting for its return. Stop.cmd still works.' }
            Start-Sleep -Seconds 1
        }
        if ($seenStep -lt $manifest.training.max_steps) { throw 'WORKER_EXITED: check host availability and GPU runtime; rejoin with the same invite and cache.' }
        Phase 'complete'
        $record.final_status = $status
    }
} catch {
    [IO.File]::WriteAllText((Join-Path $controlDir ($role+'-last-error.txt')), ($_ | Out-String)+$_.ScriptStackTrace, $utf8)
    $message = [string]$_.Exception.Message
    if ($message -notmatch '^[A-Z_]+:') { $message = 'CONNECTION_OR_PREREQUISITE_FAILED: check Docker, Tailscale login/device sharing, host service and HTTPS DNS/TCP 443; retry the same invite. Large files are kept only after checksum verification.' }
    Write-Host $message -ForegroundColor Yellow
    if ($record) { $record.error_code = $message.Split(':')[0]; $record.phase='error' }
    if ($message.StartsWith('OWNER_STOP:')) { $exitCode=0; if ($record) { $record.phase='left' } } else { $exitCode=1 }
} finally {
    if ($container) {
        Docker @('stop','--timeout','2',$container) -AllowFailure | Out-Null
        Docker @('rm',$container) -AllowFailure | Out-Null
    }
    if ($record) {
        $record.wall_seconds=$clock.Elapsed.TotalSeconds
        if ($client -and $record.phase -in @('error','left')) {
            try { $stopFile=''; Json-Request '/client' @{phase=$record.phase;error_code=$record.error_code} | Out-Null } catch {}
        }
        if ($record.job) { [IO.File]::WriteAllText((Join-Path $Cache ('p3-join-'+$record.job+'-'+$role+'-'+$attempt+'.json')), ($record | ConvertTo-Json -Depth 16), $utf8) }
    }
    if ($envFile -and (Test-Path -LiteralPath $envFile)) { Remove-Item -LiteralPath $envFile -Force }
    if ($client) { $client.Dispose() }
}
exit $exitCode
