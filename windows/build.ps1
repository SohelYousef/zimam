# Windows 10/11 x64. No NuGet, global Python or additional SDK required.
param([string]$OfflineCache)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
Add-Type -AssemblyName System.Drawing
$compiler=Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$dir=Join-Path $PSScriptRoot 'dist'
New-Item $dir -ItemType Directory -Force | Out-Null
# Trace the project's existing docs/mark.svg at multiple resolutions.
$ms=[IO.MemoryStream]::new()
$writer=[IO.BinaryWriter]::new($ms)
$sizes=@(16,24,32,48,64,128,256)
$writer.Write([uint16]0); $writer.Write([uint16]1); $writer.Write([uint16]$sizes.Count)
$entries=@()
$offset=6+16*$sizes.Count
foreach($size in $sizes){
    $bmp=[Drawing.Bitmap]::new($size,$size)
    $g=[Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.ScaleTransform($size/56.0,$size/56.0)
    $g.FillEllipse([Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(20,33,26)),0,0,56,56)
    $g.TranslateTransform(4,8)
    $brush=[Drawing.SolidBrush]::new([Drawing.Color]::FromArgb(192,239,130))
    foreach($shape in @('1,4 17,8 22,14 8,12','47,4 31,8 26,14 40,12','9,15 17,17 24,28 31,17 39,15 24,39','20,5 24,1 28,5 24,9')){
        [Drawing.Point[]]$points=foreach($pair in $shape.Split(' ')){ $x,$y=$pair.Split(','); [Drawing.Point]::new([int]$x,[int]$y) }
        $g.FillPolygon($brush,$points)
    }
    $png=[IO.MemoryStream]::new()
    $bmp.Save($png,[Drawing.Imaging.ImageFormat]::Png)
    $entries+=,($png.ToArray())
    $writer.Write([byte]($size%256));$writer.Write([byte]($size%256))
    $writer.Write([uint16]0);$writer.Write([uint16]1);$writer.Write([uint16]32)
    $writer.Write([uint32]$png.Length);$writer.Write([uint32]$offset)
    $offset+=$png.Length
    $brush.Dispose();$g.Dispose();$bmp.Dispose();$png.Dispose()
}
foreach($entry in $entries){$writer.Write([byte[]]$entry)}
[IO.File]::WriteAllBytes("$dir\zimam.ico",$ms.ToArray())
$writer.Dispose();$ms.Dispose()
$opts=@('/nologo','/target:winexe','/optimize+','/platform:x64','/codepage:65001','/win32manifest:app.manifest','/win32icon:dist\zimam.ico',
    '/r:Microsoft.CSharp.dll','/r:System.Drawing.dll','/r:System.Windows.Forms.dll','/r:System.Core.dll','/r:System.IO.Compression.dll','/r:System.IO.Compression.FileSystem.dll')
& $compiler @opts /out:dist\ZIMAM.exe Host.cs Launcher.cs
if($LASTEXITCODE){throw 'Launcher build failed'}
$setup='ZIMAM-Setup-2.2.1-x64.exe'
& $compiler @opts "/out:dist\$setup" /resource:dist\ZIMAM.exe,ZIMAM.exe /resource:packages.tsv,packages.tsv /resource:stage.py,stage.py /resource:desktop.py,desktop.py Host.cs Engine.cs Setup.cs
if($LASTEXITCODE){throw 'Setup build failed'}
Get-FileHash "$dir\$setup"
if($OfflineCache){
    # Private media only. Check redistribution rights before sharing any combined package.
    $offline=Join-Path $dir 'ZIMAM-Offline-2.2.1-x64.exe'
    $out=[IO.File]::Create($offline)
    try{
        $source=[IO.File]::OpenRead("$dir\$setup")
        try{$source.CopyTo($out)}finally{$source.Dispose()}
        foreach($row in Get-Content packages.tsv){
            $kind,$name,$count,$sha,$url=$row.Split([char]9)
            $file=Join-Path $OfflineCache $sha
            if((Get-FileHash $file).Hash -ne $sha){throw "Integrity failure $name"}
            $source=[IO.File]::OpenRead($file)
            try{$source.CopyTo($out)}finally{$source.Dispose()}
        }
        $end=[Text.Encoding]::ASCII.GetBytes('ZIMAM-OFFLINE-221')
        $out.Write($end,0,$end.Length)
    }finally{$out.Dispose()}
    Get-FileHash $offline
}
