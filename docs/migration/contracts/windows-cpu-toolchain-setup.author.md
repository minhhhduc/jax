# Windows CPU toolchain setup proposal

Status: reviewable, no-install setup evidence for the selected Windows
x86-64 CPU target. This document does not authorize installation, elevation,
reboot, Python execution, Bazel queries/builds, or a native algorithm change.
The pinned XLA/JAX source and the PJRT C ABI remain unchanged.

## Required versions and the local-layout result

The inspected XLA Windows toolchain configuration requires LLVM 19.1.7,
MSVC's v143 14.44.35207 tool directory, and Windows SDK family
10.0.26100.0. The Visual Studio release/component versions are not the same
as the tool directory names: the fixed 17.14 bootstrapper below exposes the
14.44 component, while the SDK installer is a servicing release in the
26100 family.

No usable compiler or SDK was found in the worktree or the bounded standard
install paths. In particular, the expected `clang-cl.exe`, `lld-link.exe`,
MSVC `cl.exe`/`link.exe`, and SDK `rc.exe`/headers were absent. The worktree
cache contains only the verified installers and metadata; it is not an
installed toolchain. MinGW 15.2 is present but is not an ABI-compatible
replacement for the selected clang-cl/MSVC/Windows-SDK target.

LLVM has an official Windows archive asset as well as the installer. The
archive is the only plausible workspace-local layout, but its complete
payload and signature were not acquired here; no unsupported extraction or
portable layout is claimed. Microsoft does not provide a supported portable
MSVC/Windows-SDK package in the inspected release/component documentation.
Visual Studio `--layout` creates a workspace-local download cache, not a
workspace-local compiler installation; the subsequent component installation
still changes machine/global Visual Studio state and may require elevation.

## Official artifacts acquired and hashed

All files below are ignored under
`target/windows-cpu-build-cache/toolchain-metadata/`. They were downloaded
without executing an installer. SHA-256 values were computed locally.

| Purpose | Official source and pinned identity | Observed bytes / SHA-256 |
| --- | --- | --- |
| LLVM 19.1.7 Windows installer | [LLVM GitHub release API](https://api.github.com/repos/llvm/llvm-project/releases/tags/llvmorg-19.1.7), asset `LLVM-19.1.7-win64.exe`; URL `https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7/LLVM-19.1.7-win64.exe` | 352,071,563 bytes; `f19ae5bc4823ac69ec01dc2ded503ec80a04ad2208dda1595d1f0413c148ef90`. The byte count matches the official API asset metadata; detached signature verification is still pending. |
| LLVM detached signature | asset URL `https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7/LLVM-19.1.7-win64.exe.sig` | 543 bytes; `c6a4a4630dcdb3c0ff1675925a63892fa722af5e47cf8c624fac9d812e103d6b`. Signature-key acquisition and verification remain pending. |
| Visual Studio 17.14 Build Tools bootstrapper | [Visual Studio 2022 release history](https://learn.microsoft.com/en-us/visualstudio/releases/2022/release-history), fixed `17.14.0` Build Tools URL `https://download.visualstudio.microsoft.com/download/pr/f50ab15d-99d5-43aa-b0b4-496b6cb1e574/8e8630e8383f68b7d2110c409dc7b2df6ae3ac92254612952eeb6a1e40207105/vs_BuildTools.exe` | 4,458,704 bytes; `8e8630e8383f68b7d2110c409dc7b2df6ae3ac92254612952eeb6a1e40207105`; PE product `17.14.0`, file `17.14.36109.1`. |
| Windows SDK 26100 initial servicing installer | [Microsoft SDK archive](https://learn.microsoft.com/en-us/windows/apps/windows-sdk/downloads-archive), `10.0.26100.1742` link `https://go.microsoft.com/fwlink/?linkid=2286561`, resolved Microsoft URL `https://download.microsoft.com/download/e/b/3/eb320eb1-b21e-4e6e-899e-d6aec552ecb0/KIT_BUNDLE_WINDOWSSDK_MEDIACREATION/winsdksetup.exe` | 1,446,968 bytes; `a8e6b6cc2dcec9fdd4c35553a4cbf288c9ce5e4761d7a2762f06a3a95f1e530d`; PE product/file `10.1.26100.1742`. This is a setup bootstrapper, not the installed payload size. |

The LLVM GitHub API does not publish a digest for this asset. The completed
download was hashed locally and its byte count matches the API metadata. A
third-party package page reports the same SHA-256, but it is not treated as
primary evidence; detached signature verification remains required before
use.

The VS and SDK bootstrapper byte counts are real downloads, not estimates of
the installed footprint. No Visual Studio layout or SDK installation was run,
so claiming a payload/install size from an invented estimate would be unsafe.
The first permitted acquisition step should use the VS layout manifest to
record package byte totals before any installation approval.

## Exact component mapping

The Microsoft [Build Tools workload/component
catalog](https://learn.microsoft.com/en-us/visualstudio/install/workload-component-id-vs-build-tools)
records these exact IDs in the 17.14 catalog:

* `Microsoft.VisualStudio.Workload.VCTools` — Desktop development with C++;
* `Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64` — MSVC v143
  x64/x86 build tools, v14.44-17.14, catalog package `17.14.36015.10`;
* `Microsoft.VisualStudio.Component.Windows11SDK.26100` — Windows 11 SDK
  10.0.26100.x (the 17.14 page lists servicing build 10.0.26100.3916).

The workload is included for its supported C++ toolchain registration; the
two explicit components pin the architecture and SDK family. ARM, Spectre,
ATL, MFC, C++/CLI, and newer SDK components are not selected. The catalog's
servicing version must be checked against the required 14.44.35207 and
10.0.26100.0 paths after installation; changing to a newer major family is
not authorized by this document.

## No-execute setup sequence

The following commands are proposals only. They have not been run. Paths are
worktree-local until the final install command; replace the placeholder with
the absolute worktree path after review.

First acquire a workspace-local Visual Studio layout (download/cache only),
then inspect its package manifests and record the actual package sizes:

```text
vs_BuildTools-17.14.0.exe --layout <WORKTREE>\\target\\windows-cpu-build-cache\\vs-layout --lang en-US --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.26100 --wait
```

The [Microsoft command-line documentation](https://learn.microsoft.com/en-us/visualstudio/install/use-command-line-parameters-to-install-visual-studio)
defines `--layout`, repeated `--add`, `--lang`, and `--wait`. `--noWeb` may
be added only when the layout has been verified complete. A layout is not an
installed compiler and does not satisfy the build by itself.

If the user later approves the required global installation, the exact
reviewed command is:

```text
vs_BuildTools-17.14.0.exe --quiet --wait --norestart --installPath "C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools" --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.26100 --lang en-US
```

This command is intentionally not executed. Microsoft documents that
installation can require administrator rights; `--norestart` suppresses an
automatic reboot, while exit code 3010 means success with a reboot still
required. It modifies global Visual Studio state. The standalone SDK
bootstrapper is retained only as provenance; the supported component command
above is the reproducible way to select the SDK alongside MSVC, and no
unverified SDK switch syntax is proposed.

LLVM's official installer is also not executed. Its complete download,
official signature verification, and an official source for its unattended
installation/path option must be completed before adding an LLVM command.
The partial installer must not be used. The official archive alternative may
be evaluated only after its full asset and detached signature are acquired and
verified; no arbitrary LLVM build or MinGW substitution is permitted.

## Post-install acceptance gate

Only after the user approves the global operation and the installers pass
integrity checks should the worker verify, in bounded paths, that:

1. LLVM `clang-cl --version`, `lld-link --version`, and `llvm-lib --version`
   report 19.1.7;
2. MSVC resolves to `14.44.35207` under the x64 host tools;
3. SDK headers/libs and `rc.exe` resolve to the `10.0.26100.0` family;
4. the XLA toolchain's existing paths and export overlay can consume those
   tools without changing C/C++ algorithms, headers, ABI flags, or Python
   loading behavior.

No backend compile, DLL execution, native CPU runtime claim, Bazel query, or
Python action is part of this setup evidence.

## Remaining blockers

* Verify the completed LLVM installer with its detached signature and an
  independently obtained primary key/check before installation (the local
  SHA-256 and official byte count already match).
* Acquire the VS layout and record its actual package-manifest download and
  install sizes; this was deliberately not run.
* Obtain user approval for the explicitly global Visual Studio installation,
  elevation, and any reboot required by return code 3010.
* After installation, verify the exact MSVC/SDK directory revisions rather
  than assuming the catalog servicing versions preserve the pinned paths.
* The separate Python-free repository/loading proof and selected CPU build
  gate remain active; this document does not close them.

