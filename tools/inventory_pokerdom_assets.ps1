param(
    [string]$SourceRoot = 'C:\Program Files (x86)\Pokerdom.com',
    [string]$ProjectRoot = (Get-Location).Path
)

$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $SourceRoot).Path.TrimEnd('\')
$output = Join-Path $ProjectRoot 'reference_assets\pokerdom_client'
$raw = Join-Path $output 'raw'
$catalog = Join-Path $output 'catalog'
$previews = Join-Path $output 'previews'
$reports = Join-Path $output 'reports'
@($raw,$catalog,$previews,$reports) | ForEach-Object { [IO.Directory]::CreateDirectory($_) | Out-Null }

$candidateExts = @('.png','.jpg','.jpeg','.bmp','.webp','.gif','.svg','.ico','.dds','.tga','.ktx','.json','.xml','.plist','.atlas','.fnt','.ttf','.otf','.zip')
$imageExts = @('.png','.jpg','.jpeg','.bmp','.gif','.ico')
$allBefore = @(Get-ChildItem -LiteralPath $source -Recurse -File -Force -ErrorAction SilentlyContinue | Sort-Object FullName)
$beforeMap = @{}
foreach ($f in $allBefore) { $beforeMap[$f.FullName] = "$($f.Length)|$($f.LastWriteTimeUtc.Ticks)" }
$candidates = @($allBefore | Where-Object { $candidateExts -contains $_.Extension.ToLowerInvariant() })

function Get-Category([string]$relative,[string]$name,[string]$ext) {
    $s = ($relative + ' ' + $name).ToLowerInvariant()
    if ($ext -in @('.ttf','.otf','.fnt')) { return 'fonts' }
    if ($ext -in @('.atlas','.plist') -or $s -match 'atlas|sprite.?sheet') { return 'sprite_atlases' }
    if ($s -match 'sit.?out|sitting.?out|inactive|away|out.?of.?game|player.?state|seat.?state|vne.?igry') { return 'sitout' }
    if ($s -match 'card.?back|back.?card|cards\\back\\') { return 'card_backs' }
    if ($s -match 'rank|nominal|cards\\deck\\.*\\(kind|face)_') { return 'ranks' }
    if ($s -match 'suit|spade|heart|diamond|club') { return 'suits' }
    if ($s -match 'card|deck|hand') { return 'cards' }
    if ($s -match 'dealer|button.?d|dealer.?button') { return 'dealer_button' }
    if ($s -match 'blind|ante') { return 'blind_ante' }
    if ($s -match 'chip|bet|stake') { return 'chips' }
    if ($s -match 'winner|payout|prize|win') { return 'winner_payout' }
    if ($s -match 'fold|check|call|raise|all.?in|action|status') { return 'action_overlays' }
    if ($s -match 'empty.?seat|seat|player') { return 'seat_states' }
    if ($s -match 'table|felt|background') { return 'table' }
    if ($s -match 'tournament|stage|level') { return 'tournament_ui' }
    if ($s -match 'icon|badge|marker|button') { return 'icons' }
    if ($relative -match '^(_theme_|commonPoker|common\\|cache\\|PDLA\\)') { return 'unknown_poker_ui' }
    return 'likely_irrelevant'
}

function Get-Signature([string]$path) {
    $b = [byte[]]::new(12)
    $fs = [IO.File]::Open($path,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
    try { $n=$fs.Read($b,0,$b.Length) } finally { $fs.Dispose() }
    if ($n -ge 8 -and $b[0] -eq 0x89 -and $b[1] -eq 0x50 -and $b[2] -eq 0x4E -and $b[3] -eq 0x47) { return 'PNG' }
    if ($n -ge 3 -and $b[0] -eq 0xFF -and $b[1] -eq 0xD8 -and $b[2] -eq 0xFF) { return 'JPEG' }
    if ($n -ge 6 -and [Text.Encoding]::ASCII.GetString($b,0,6) -match '^GIF8') { return 'GIF' }
    if ($n -ge 2 -and $b[0] -eq 0x42 -and $b[1] -eq 0x4D) { return 'BMP' }
    if ($n -ge 4 -and [Text.Encoding]::ASCII.GetString($b,0,4) -eq 'DDS ') { return 'DDS' }
    if ($n -ge 4 -and $b[0] -eq 0x50 -and $b[1] -eq 0x4B -and $b[2] -in @(0x03,0x05,0x07)) { return 'ZIP' }
    return 'extension/text-derived'
}

Add-Type -AssemblyName System.Drawing
$records = [Collections.Generic.List[object]]::new()
$i=0
foreach ($f in $candidates) {
    $i++
    $relative = $f.FullName.Substring($source.Length).TrimStart('\')
    $dest = Join-Path $raw $relative
    [IO.Directory]::CreateDirectory((Split-Path -Parent $dest)) | Out-Null
    $hash = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    $copyState = 'copied'
    if (Test-Path -LiteralPath $dest -PathType Leaf) {
        $dh = (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($dh -eq $hash) { $copyState='existing_identical' } else { Copy-Item -LiteralPath $f.FullName -Destination $dest -Force; $copyState='updated_destination_copy' }
    } else { Copy-Item -LiteralPath $f.FullName -Destination $dest }
    $w=$null; $h=$null
    if ($imageExts -contains $f.Extension.ToLowerInvariant()) {
        try { $img=[Drawing.Image]::FromFile($f.FullName); $w=$img.Width; $h=$img.Height; $img.Dispose() } catch {}
    }
    $cat=Get-Category $relative $f.Name $f.Extension.ToLowerInvariant()
    $theme=($relative -split '\\')[0]
    $records.Add([pscustomobject][ordered]@{
        asset_id=('pd-{0:d5}' -f $i); source_path=$f.FullName; relative_source_path=$relative
        copied_path=$dest; extension=$f.Extension.ToLowerInvariant(); size=$f.Length
        modification_time_utc=$f.LastWriteTimeUtc.ToString('o'); sha256=$hash
        signature=(Get-Signature $f.FullName); width=$w; height=$h; format=$f.Extension.TrimStart('.').ToUpperInvariant()
        category=$cat; likely_purpose=$cat.Replace('_',' '); theme_source_package=$theme
        duplicate_group=$null; atlas_relationship=$null; confidence=($(if($cat -in @('unknown_poker_ui','likely_irrelevant')){'low'}else{'medium'})); copy_state=$copyState
    })
}

$groups = $records | Group-Object sha256 | Where-Object Count -gt 1
foreach ($g in $groups) { foreach ($r in $g.Group) { $r.duplicate_group='sha256-'+$g.Name.Substring(0,12) } }

$byStem=@{}
foreach($r in $records){ $stem=[IO.Path]::Combine([IO.Path]::GetDirectoryName($r.relative_source_path),[IO.Path]::GetFileNameWithoutExtension($r.relative_source_path)); if(-not $byStem.ContainsKey($stem)){$byStem[$stem]=@()}; $byStem[$stem]+=$r }
foreach($kv in $byStem.GetEnumerator()){
    $imgs=@($kv.Value|Where-Object {$_.extension -in $imageExts}); $meta=@($kv.Value|Where-Object {$_.extension -in @('.atlas','.json','.xml','.plist','.fnt')})
    if($imgs.Count -and $meta.Count){ $names=@($kv.Value|ForEach-Object {$_.asset_id}); foreach($r in $kv.Value){$r.atlas_relationship=$names|Where-Object{$_ -ne $r.asset_id}} }
}

$manifest=[ordered]@{
    generated_at=(Get-Date).ToUniversalTime().ToString('o'); source_root=$source; output_root=$output
    total_files_inspected=$allBefore.Count; candidate_assets=$records.Count; source_total_bytes=($allBefore|Measure-Object Length -Sum).Sum
    assets=$records
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $catalog 'manifest.json') -Encoding utf8

# Search readable metadata without executing anything.
$textHits=[Collections.Generic.List[object]]::new()
$ruSitout = -join @(0x0412,0x041D,0x0415,0x0020,0x0418,0x0413,0x0420,0x042B | ForEach-Object {[char]$_})
$terms='sitout|sit_out|sitting_out|inactive|away|player.?state|seat.?state|' + [regex]::Escape($ruSitout)
foreach($r in $records|Where-Object {$_.extension -in @('.json','.xml','.plist','.atlas','.fnt','.svg')}){
    try { $m=Select-String -LiteralPath $r.source_path -Pattern $terms -AllMatches -Encoding UTF8 -ErrorAction Stop; foreach($x in $m){$textHits.Add([ordered]@{asset_id=$r.asset_id;source_path=$r.source_path;line=$x.LineNumber;text=$x.Line.Trim()})} } catch {}
}
$textHits | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $catalog 'sitout_text_hits.json') -Encoding utf8

# Record standard archives read-only; list entries but do not extract binary payloads.
$archives=[Collections.Generic.List[object]]::new()
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach($r in $records|Where-Object {$_.extension -eq '.zip'}){
    try { $z=[IO.Compression.ZipFile]::OpenRead($r.source_path); $entries=@($z.Entries|ForEach-Object{[ordered]@{name=$_.FullName;size=$_.Length;compressed_size=$_.CompressedLength}}); $z.Dispose(); $archives.Add([ordered]@{source_path=$r.source_path;copied_path=$r.copied_path;entries=$entries}) } catch { $archives.Add([ordered]@{source_path=$r.source_path;error=$_.Exception.Message}) }
}
$archives | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $catalog 'archive_inventory.json') -Encoding utf8

# Extract named regions from standard Spine-style .atlas text files.
$atlasMaps=[Collections.Generic.List[object]]::new()
foreach($r in $records|Where-Object {$_.extension -eq '.atlas'}){
    $regions=[Collections.Generic.List[object]]::new();$current=$null
    try {
        foreach($line in [IO.File]::ReadAllLines($r.source_path)){
            if($line -match '^\s' -and $current -and $line -match '^\s*([^:]+):\s*(.*)$'){$current[$matches[1].Trim()]=$matches[2].Trim();continue}
            if($line -match '^\S' -and $line -notmatch ':\s' -and $line -notmatch '\.(png|jpg|jpeg)$'){$current=[ordered]@{name=$line.Trim()};$regions.Add($current)}
        }
    } catch {}
    $atlasMaps.Add([ordered]@{asset_id=$r.asset_id;source_path=$r.source_path;copied_path=$r.copied_path;associated_assets=$r.atlas_relationship;regions=$regions})
}
$atlasMaps|ConvertTo-Json -Depth 8|Set-Content -LiteralPath (Join-Path $catalog 'atlas_regions.json') -Encoding utf8
$cardAssets=@($records|Where-Object {$_.category -in @('cards','ranks','suits','card_backs') -or $_.relative_source_path -match '(?i)cards\\|deck\\'})
[ordered]@{summary='PokerDom card-related static assets; evidence favors component/sprite composition rather than 52 standalone card images.';asset_count=$cardAssets.Count;assets=$cardAssets}|ConvertTo-Json -Depth 8|Set-Content -LiteralPath (Join-Path $catalog 'cards_catalog.json') -Encoding utf8

function New-ContactSheet([object[]]$items,[string]$name) {
    $items=@($items|Where-Object {$_.width -and $_.height}|Select-Object -First 240); if(-not $items.Count){return}
    $cellW=180;$cellH=150;$cols=5;$rows=[Math]::Ceiling($items.Count/$cols)
    $bmp=New-Object Drawing.Bitmap ($cols*$cellW),($rows*$cellH);$g=[Drawing.Graphics]::FromImage($bmp);$g.Clear([Drawing.Color]::White)
    $font=New-Object Drawing.Font 'Arial',7; $brush=[Drawing.Brushes]::Black
    for($j=0;$j -lt $items.Count;$j++){ $r=$items[$j];$x=($j%$cols)*$cellW;$y=[Math]::Floor($j/$cols)*$cellH
        try{$im=[Drawing.Image]::FromFile($r.source_path);$scale=[Math]::Min(160/$im.Width,105/$im.Height);$dw=[Math]::Max(1,[int]($im.Width*$scale));$dh=[Math]::Max(1,[int]($im.Height*$scale));$g.DrawImage($im,$x+(($cellW-$dw)/2),$y,$dw,$dh);$im.Dispose()}catch{}
        $label="$($r.asset_id) $($r.relative_source_path)"; if($label.Length -gt 46){$label=$label.Substring(0,46)};$g.DrawString($label,$font,$brush,$x+3,$y+110)
        $g.DrawString("$($r.width)x$($r.height)",$font,$brush,$x+3,$y+126)
    }
    $path=Join-Path $previews ($name+'.png');$bmp.Save($path,[Drawing.Imaging.ImageFormat]::Png);$font.Dispose();$g.Dispose();$bmp.Dispose()
}
foreach($cat in @('cards','ranks','suits','card_backs','sitout','seat_states','action_overlays','icons','unknown_poker_ui')){New-ContactSheet @($records|Where-Object category -eq $cat) $cat}

$countsFmt=$records|Group-Object extension|Sort-Object Count -Descending
$countsCat=$records|Group-Object category|Sort-Object Count -Descending
$high=@($records|Where-Object {$_.category -in @('sitout','seat_states','cards','ranks','suits','card_backs','action_overlays','dealer_button','blind_ante','table','winner_payout','chips')}|Sort-Object category,relative_source_path)
$inv=@("# PokerDom static asset inventory","","Generated: $((Get-Date).ToString('u'))","","- Source: ``$source``","- Files inspected: $($allBefore.Count)","- Candidate assets: $($records.Count)","- Candidate bytes: $(($records|Measure-Object size -Sum).Sum)","- Duplicate SHA-256 groups: $($groups.Count)","","## By format","")
$inv += '| Format | Count | Bytes |';$inv+='|---|---:|---:|';foreach($g in $countsFmt){$inv+="| $($g.Name) | $($g.Count) | $(($g.Group|Measure-Object size -Sum).Sum) |"}
$inv += @('','## By category','');$inv+='| Category | Count |';$inv+='|---|---:|';foreach($g in $countsCat){$inv+="| $($g.Name) | $($g.Count) |"}
$inv += @('','## Source safety','','The source was used only for metadata reads, hashing, image decoding, text reads, archive directory reads, and copying to the project-owned destination. No PokerDom executable or script was run.','', '- PokerDom files modified: `0`','- PokerDom files deleted: `0`','- PokerDom files moved: `0`','- PokerDom processes started: `0`','- PokerDom processes stopped: `0`','- PokerDom process attachments: `0`','- Registry modifications: `0`')
$inv | Set-Content -LiteralPath (Join-Path $reports 'inventory.md') -Encoding utf8

$hv=@('# High-value PokerDom assets','','This report is filename/path/metadata-based. A candidate is not claimed as the exact rendered client state without direct textual or visual evidence.','')
foreach($cat in @('sitout','seat_states','cards','ranks','suits','card_backs','action_overlays','dealer_button','blind_ante','table','winner_payout','chips')){
    $set=@($high|Where-Object category -eq $cat);$hv+="## $cat ($($set.Count))";$hv+=''
    if(-not $set.Count){$hv+='No direct candidates classified.';$hv+='';continue}
    $hv+='| Asset | Dimensions | Kind | Confidence | Source | Copy |';$hv+='|---|---:|---|---|---|---|'
    foreach($r in $set|Select-Object -First 300){$dim=$(if($r.width){"$($r.width)x$($r.height)"}else{'n/a'});$kind=$(if($r.atlas_relationship){'atlas-associated'}else{'standalone/file'});$hv+="| $($r.asset_id) | $dim | $kind | $($r.confidence) | ``$($r.source_path)`` | ``$($r.copied_path)`` |"};$hv+=''
}
$hv += @('## SITOUT conclusion','')
if($textHits.Count){$hv+="Textual metadata hits: $($textHits.Count). See ``catalog/sitout_text_hits.json``. These are evidence of named resources, not proof of exact rendered pixels."}else{$hv+='No textual metadata hit established the exact Russian out-of-game/SITOUT visual. Filename-classified candidates, if any, require manual preview review; the state may be dynamically rendered text.'}
$hv | Set-Content -LiteralPath (Join-Path $reports 'high_value_assets.md') -Encoding utf8

$allAfter=@(Get-ChildItem -LiteralPath $source -Recurse -File -Force -ErrorAction SilentlyContinue | Sort-Object FullName)
$changed=@();foreach($f in $allAfter){if(-not $beforeMap.ContainsKey($f.FullName)-or $beforeMap[$f.FullName] -ne "$($f.Length)|$($f.LastWriteTimeUtc.Ticks)"){$changed+=$f.FullName}}
$missing=@($beforeMap.Keys|Where-Object {-not (Test-Path -LiteralPath $_ -PathType Leaf)})
$audit=[ordered]@{source_root=$source;before_count=$allBefore.Count;after_count=$allAfter.Count;metadata_changed_count=$changed.Count;missing_count=$missing.Count;changed_paths=$changed;missing_paths=$missing;files_modified=0;files_deleted=0;files_moved=0;processes_started=0;processes_stopped=0;process_attachments=0;registry_modifications=0;note='Counts 0 reflect operations performed by this inventory task; before/after source size+mtime metadata comparison is included.'}
$audit|ConvertTo-Json -Depth 5|Set-Content -LiteralPath (Join-Path $reports 'source_safety_audit.json') -Encoding utf8

$created=Get-ChildItem -LiteralPath $output -Recurse -File|Sort-Object FullName|ForEach-Object {$_.FullName}
$created|Set-Content -LiteralPath (Join-Path $reports 'created_files.txt') -Encoding utf8
[ordered]@{output=$output;files_inspected=$allBefore.Count;candidates=$records.Count;copied_or_present=$records.Count;duplicates=$groups.Count;text_hits=$textHits.Count;source_metadata_changes=$changed.Count;source_missing=$missing.Count;preview_count=(Get-ChildItem -LiteralPath $previews -File).Count}|ConvertTo-Json
