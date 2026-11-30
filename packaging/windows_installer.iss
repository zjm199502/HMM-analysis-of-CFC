; Inno Setup script for the Windows installer (built in GitHub Actions).
; Per-user install: no administrator rights needed. Pass /DAppVersion=x.y.z to ISCC.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define AppName "HMM-CFC"
#define AppExe "HMM-CFC.exe"

[Setup]
AppId={{6F1B7C2E-4C1A-4E8B-9A57-3D2B8C1E5F10}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=HMM-CFC
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
OutputDir=..\installer
OutputBaseFilename=HMM-CFC-{#AppVersion}-Windows-x64-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#AppExe}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ChangesAssociations=yes
CloseApplications=yes

[Languages]
#ifexist "compiler:Languages\ChineseSimplified.isl"
Name: "zh"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\HMM-CFC\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
; Double-click a .hmmcfc project to open it
Root: HKCU; Subkey: "Software\Classes\.hmmcfc"; ValueType: string; ValueName: ""; ValueData: "HMMCFC.Project"; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\HMMCFC.Project"; ValueType: string; ValueName: ""; ValueData: "HMM-CFC 项目"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\HMMCFC.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"
Root: HKCU; Subkey: "Software\Classes\HMMCFC.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
