; Inno Setup script of the Windows installer.
;   ISCC.exe /DAppVersion=1.0.5 /DSourceDir=..\dist\DeepLiveCam portable\installer.iss
; Output: dist\installer\DeepLiveCam-Setup.exe plus DeepLiveCam-Setup-N.bin
; files (GitHub caps a release file at 2 GB, so the data is split). Keep all
; of them in one folder and run the .exe.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\DeepLiveCam"
#endif

[Setup]
AppId={{1C55721F-49A5-484C-A279-846FA5F8A8B6}
AppName=Deep-Live-Cam
AppVerName=Deep-Live-Cam {#AppVersion}
AppVersion={#AppVersion}
AppPublisher=Deep-Live-Cam
VersionInfoVersion={#AppVersion}
; Per-user install by default: no admin prompt, and the app can update its
; own files. The dialog still offers an all-users install.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
DefaultDirName={autopf}\DeepLiveCam
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist\installer
OutputBaseFilename=DeepLiveCam-Setup
SetupIconFile=..\assets\app_icon.ico
UninstallDisplayIcon={app}\DeepLiveCam.exe
UninstallDisplayName=Deep-Live-Cam
WizardStyle=modern
Compression=lzma2/fast
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=1900000000
SlicesPerDisk=1
ExtraDiskSpaceRequired=500000000
CloseApplications=yes

[Languages]
#ifexist "ChineseSimplified.isl"
Name: "zh"; MessagesFile: "ChineseSimplified.isl"
#else
Name: "en"; MessagesFile: "compiler:Default.isl"
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Deep-Live-Cam"; Filename: "{app}\DeepLiveCam.exe"; WorkingDir: "{app}"
Name: "{autoprograms}\Deep-Live-Cam (debug console)"; Filename: "{app}\Start.bat"; WorkingDir: "{app}"; IconFilename: "{app}\DeepLiveCam.exe"
Name: "{autodesktop}\Deep-Live-Cam"; Filename: "{app}\DeepLiveCam.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\DeepLiveCam.exe"; Description: "{cm:LaunchProgram,Deep-Live-Cam}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Files the app made at run time. Settings and saved faces are kept in
; %APPDATA%\DeepLiveCam and survive an uninstall.
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\modules"
Type: filesandordirs; Name: "{app}\live_translator"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\__pycache__"
