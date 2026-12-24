param(
    [string]$SourceRoot = (Join-Path $env:APPDATA 'osu'),
    [string]$RuntimeRoot = (Join-Path $env:USERPROFILE 'osu-ai-lab\lazer'),
    [string]$Output = (Join-Path $env:USERPROFILE 'osu-ai-lab\skins\selected-original.osk'),
    [switch]$InspectOnly
)
$ErrorActionPreference = 'Stop'
# Read just the selected skin ID; never load credentials or start the original client.
$skinLine = [IO.File]::ReadLines((Join-Path $SourceRoot 'game.ini')) | Where-Object { $_ -match '^Skin\s*=' } | Select-Object -First 1
$skinId = [Guid](($skinLine -split '=', 2)[1].Trim())
Add-Type -Path (Join-Path $RuntimeRoot 'MongoDB.Bson.dll')
Add-Type -Path (Join-Path $RuntimeRoot 'Realm.dll')
[void][Runtime.InteropServices.NativeLibrary]::Load((Join-Path $RuntimeRoot 'realm-wrappers.dll'))
$cfg = [Realms.RealmConfiguration]::new((Join-Path $SourceRoot 'client.realm'))
$cfg.IsReadOnly = $true
$cfg.IsDynamic = $true
$realm = [Realms.Realm]::GetInstance($cfg)
try {
    $skin = $realm.DynamicApi.Find('Skin', [Nullable[Guid]]$skinId)
    if ($null -eq $skin) { throw 'Selected skin not found' }
    $name = $skin.DynamicApi.Get[string]('Name')
    $creator = $skin.DynamicApi.Get[string]('Creator')
    $files = $skin.DynamicApi.GetList[Realms.IRealmObjectBase]('Files')
    if ($InspectOnly) {
        [ordered]@{ skin_id=$skinId; name=$name; creator=$creator; files=$files.Count } | ConvertTo-Json
        return
    }
    if (Test-Path -LiteralPath $Output) { throw 'Output already exists; choose a new export path' }
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($Output))
    $archive = [IO.Compression.ZipFile]::Open($Output, [IO.Compression.ZipArchiveMode]::Create)
    $manifest = @()
    try {
        foreach ($usage in $files) {
            $filename = $usage.DynamicApi.Get[string]('Filename').Replace('\', '/')
            if ([IO.Path]::IsPathRooted($filename) -or $filename.Split('/') -contains '..') { throw 'Invalid skin member path' }
            $file = $usage.DynamicApi.Get[Realms.IRealmObjectBase]('File')
            $hash = $file.DynamicApi.Get[string]('Hash')
            if ($hash -notmatch '^[a-fA-F0-9]{64}$') { throw 'Unexpected file hash' }
            $assetPath = Join-Path $SourceRoot ('files/' + $hash.Substring(0,1) + '/' + $hash.Substring(0,2) + '/' + $hash)
            if ((Get-FileHash -LiteralPath $assetPath -Algorithm SHA256).Hash -ne $hash) { throw 'Skin asset checksum mismatch' }
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $assetPath, $filename)
            $manifest += @{name=$filename; sha256=$hash}
        }
    } finally { $archive.Dispose() }
    [ordered]@{kind='selected_skin_export_only';skin_id=$skinId;name=$name;creator=$creator;files=$manifest;output=$Output} |
        ConvertTo-Json -Depth 5 | Set-Content -LiteralPath ([IO.Path]::ChangeExtension($Output, 'json')) -Encoding utf8
    [ordered]@{name=$name;creator=$creator;files=$files.Count;output=$Output} | ConvertTo-Json
} finally { $realm.Dispose() }
