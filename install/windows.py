"""Local Windows prerequisite discovery and user-controlled setup dialogs."""
import ctypes as c
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import winreg

SYSTEM = Path(os.environ["SystemRoot"]) / "System32"
PF = Path(os.environ["ProgramFiles"])
PF86 = Path(os.environ["ProgramFiles(x86)"])
PS = SYSTEM / "WindowsPowerShell/v1.0/powershell.exe"
CMD = SYSTEM / "cmd.exe"
VSWHERE = PF86 / "Microsoft Visual Studio/Installer/vswhere.exe"


def available():
    status = (c.c_uint64 * 8)()
    status[0] = c.sizeof(status)
    if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(status)):
        raise c.WinError()
    return status[2]


def job():
    # Current process owns the sole handle. Descendants cannot outlive a terminated setup.
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = c.c_void_p
    handle = c.c_void_p(kernel.CreateJobObjectW(None, None))
    if not handle:
        raise c.WinError(c.get_last_error())
    limits = (c.c_byte * 144)()
    c.c_uint32.from_buffer(limits, 16).value = 0x2000
    if not (kernel.SetInformationJobObject(handle, 9, limits, c.sizeof(limits)) and
            kernel.AssignProcessToJobObject(handle, c.c_void_p(-1))):
        raise c.WinError(c.get_last_error())
    return handle


def peak(handle):
    limits = (c.c_uint64 * 18)()
    if c.windll.kernel32.QueryInformationJobObject(handle, 9, limits, c.sizeof(limits), None):
        return limits[17]
    return "UNKNOWN"


def registry(key, field):
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key, 0, winreg.KEY_READ | winreg.KEY_WOW64_32KEY) as k:
            return winreg.QueryValueEx(k, field)[0]
    except OSError:
        return ""


def instances():
    if not VSWHERE.is_file():
        return []
    rows = json.loads(sp.check_output([VSWHERE, "-products", "*", "-version", "[18.0,19.0)",
                                      "-utf8", "-format", "json"]).decode("utf-8-sig"))
    return sorted(rows, key=lambda r: not r["productId"].endswith(".Community"))


def studio():
    kits = Path(registry(r"SOFTWARE\Microsoft\Windows Kits\Installed Roots", "KitsRoot10")
                or PF86 / "Windows Kits/10")
    if not all((kits / name).is_file() for name in ("Include/10.0.26100.0/um/Windows.h",
            "Lib/10.0.26100.0/um/x64/kernel32.lib", "bin/10.0.26100.0/x64/rc.exe",
            "bin/10.0.26100.0/x64/mt.exe", "Lib/10.0.26100.0/ucrt/x64/ucrt.lib")):
        return None
    for row in instances():
        root = Path(row["installationPath"])
        if not (root / "VC/Auxiliary/Build/vcvarsall.bat").is_file():
            continue
        for vc in root.glob("VC/Tools/MSVC/14.44.*"):
            if all((vc / "bin/Hostx64/x64" / (tool + ".exe")).is_file()
                   for tool in ("cl", "link", "lib", "dumpbin")) and (vc / "include/vector").is_file():
                return root, row["displayName"], row["installationVersion"]
    return None


def runtime():
    return all((SYSTEM / (name + ".dll")).is_file()
               for name in ("msvcp140", "vcruntime140", "vcruntime140_1", "vcomp140"))


def approve(question):
    if not sys.stdin.isatty():
        return False
    try:
        return input(question + " [y/N] ").strip().lower() in {"yes", "y"}
    except EOFError:
        return False


def launch_signed(exe, vendor, args):
    # Elevate only the official signed installer. The launcher and build stay unelevated.
    command = ("$ErrorActionPreference='Stop'; $s=Get-AuthenticodeSignature -LiteralPath $env:HR_EXE; "
               "if($s.Status -ne 'Valid' -or !$s.SignerCertificate.Subject.StartsWith($env:HR_PUBLISHER)){exit 1};"
               "$a=@{FilePath=$env:HR_EXE;Wait=$true;PassThru=$true;Verb='RunAs';"
               "WorkingDirectory=$env:SystemRoot;ErrorAction='Stop'};"
               "if($env:HR_ARGS){$a.ArgumentList=$env:HR_ARGS}; $p=Start-Process @a; exit $p.ExitCode")
    return sp.run([PS, "-NoProfile", "-NonInteractive", "-Command", command], env=dict(
        os.environ, HR_EXE=str(exe), HR_PUBLISHER="CN=" + vendor + ",", HR_ARGS=args)).returncode


class RestartRequired(RuntimeError):
    pass


def resume_command(script):
    path = str(script)
    cmd = f'"{CMD}" /d /v:off /s /c ""{path}""'
    if (not script.is_absolute() or script.name != "setup.cmd" or len(cmd) > 259 or
            path.startswith("\\\\") or any(c in path for c in '"%!\r\n&|<>^')):
        return None
    return cmd


def offer_resume(script, event, ask=approve):
    # Single use by this user only, after a real installer reboot code and opt-in.
    command = resume_command(script)
    if not command or not ask("Open Horizon setup once at your next sign-in? Keep this folder in place"):
        event("resume", "manual", False)
        return False
    import hashlib
    name = "HorizonSetup-" + hashlib.sha256(command.encode()).hexdigest()[:16]
    try:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\RunOnce",
                                0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, command)
    except OSError:
        event("resume", "manual", False)
        return False
    event("resume", "once", True)
    return True


def ensure(key, detect, reason, get, event, args="", ask=approve, launch=launch_signed):
    value = detect()
    if value:
        return value
    print(reason)
    question = ("I am eligible for Visual Studio Community and accept the linked Microsoft terms. Continue?"
                if key == "vs" else "Open the Microsoft installer and review its license?")
    yes = ask(question)
    event("intervention", key, yes)
    if not yes:
        raise RuntimeError("Permission was not granted. Nothing else will be installed. "
                           "When ready, run .\\setup.cmd in a normal interactive terminal.")
    file = get(key)
    event("installer_plan", key, args)
    print("Waiting for Microsoft setup. Allow the Windows permission prompt. This can take several minutes.")
    code = launch(file, "Microsoft Corporation", args)
    event("installer_exit", key, code)
    if code in (3010, 1641):
        raise RestartRequired("Microsoft setup requires a Windows restart.")
    if code:
        raise RuntimeError(f"Microsoft setup stopped (code {code}). Close any other installer, "
                           "check permissions and free space, then run .\\setup.cmd again.")
    value = detect()
    if not value:
        raise RuntimeError("Microsoft setup finished but the required files are missing. "
                           "Restart Windows and run .\\setup.cmd again.")
    return value


VS = ("Horizon needs Microsoft Visual Studio Community 2026 to build on this computer. "
      "Setup selects the required parts for you. Allow several GB on your Windows drive.\n"
      "Review eligibility and license terms: https://visualstudio.microsoft.com/license-terms/vs2026-ga-community/")
VC = "Horizon needs Microsoft's Visual C++ runtime (19 MB). Approve installation in its window."
OPTIONS = ("--wait --passive --norestart --add Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 "
           "--add Microsoft.VisualStudio.Component.Windows11SDK.26100 "
           "--add Microsoft.VisualStudio.Component.VC.Redist.14.Latest")


def studio_options(rows):
    for row in rows:
        if row["productId"].endswith(".Community"):
            path, channel = row["installationPath"], row.get("channelId", "")
            if (not Path(path).is_absolute() or any(x in path for x in '"\r\n') or not channel
                    or not all(x.isalnum() or x in ".-_" for x in channel)):
                raise RuntimeError("Windows reported an invalid Microsoft installation. Repair it and retry.")
            return f'modify --installPath "{path}" --channelId {channel} ' + OPTIONS
    return OPTIONS


def devtools(get, event):
    found = studio()
    if found:
        return found
    options = studio_options(instances())
    return ensure("vs", studio, VS, get, event, options)


def environment(vs, cuda, temp, run):
    root, name, version = vs
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "ProgramFiles", "ProgramFiles(x86)",
           "ProgramW6432", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "ProgramData",
           "USERPROFILE", "LOCALAPPDATA", "APPDATA", "COMPUTERNAME", "SystemDrive", "PATHEXT")
           if k in os.environ}
    env.update(PATH=os.pathsep.join(map(str, [SYSTEM, SYSTEM.parent, PS.parent, cuda / "bin"])),
               COMSPEC=str(CMD), TEMP=str(temp), TMP=str(temp), CUDA_PATH=str(cuda), CUDA_VISIBLE_DEVICES="-1",
               VSCMD_SKIP_SENDTELEMETRY="1", VSCMD_SKIP_LOGO="1", VSCMD_START_DIR=str(temp),
               VCVARS=str(root / "VC/Auxiliary/Build/vcvarsall.bat"))
    script = temp / "tools.cmd"
    script.write_text('@echo off\ncall "%VCVARS%" x64 10.0.26100.0 -vcvars_ver=14.44 >nul || exit /b 1\nset\n',
                      encoding="ascii")
    data = run([CMD, "/d", "/u", "/c", "tools.cmd"], temp, env, capture=True)
    env = {k.upper(): v for k, sep, v in (l.partition("=") for l in data.decode("utf-16le").splitlines()) if sep and k}
    if (not env.get("VCTOOLSVERSION", "").startswith("14.44.")
            or env.get("WINDOWSSDKVERSION", "").rstrip("\\") != "10.0.26100.0"
            or env.get("VSCMD_ARG_TGT_ARCH") != "x64" or env.get("VSCMD_ARG_HOST_ARCH") != "x64"):
        raise RuntimeError(VS)
    return env, dict(edition=name, version=version, msvc=env["VCTOOLSVERSION"],
                     sdk=env["WINDOWSSDKVERSION"], nvcc="12.8.93")
