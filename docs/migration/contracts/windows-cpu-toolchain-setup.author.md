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
archive is the only plausible workspace-local layout: the official release
asset is `clang+llvm-19.1.7-x86_64-pc-windows-msvc.tar.xz` (845,236,708
bytes), with a matching 543-byte detached signature. Its GitHub API entry
does not publish a digest, so the archive was not downloaded or extracted in
this audit. No unsupported extraction or portable layout is claimed.
Microsoft does not provide a supported portable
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
| LLVM 19.1.7 portable Windows archive | same official release API; URL `https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7/clang%2Bllvm-19.1.7-x86_64-pc-windows-msvc.tar.xz` | Official API declares 845,236,708 bytes and a matching `.sig` of 543 bytes. Not downloaded; no hash or extraction claim. |
| LLVM detached signature | asset URL `https://github.com/llvm/llvm-project/releases/download/llvmorg-19.1.7/LLVM-19.1.7-win64.exe.sig` | 543 bytes; `c6a4a4630dcdb3c0ff1675925a63892fa722af5e47cf8c624fac9d812e103d6b`. Signature-key acquisition and verification remain pending. |
| Visual Studio 17.14.2 Build Tools bootstrapper | [Visual Studio 2022 release history](https://learn.microsoft.com/en-us/visualstudio/releases/2022/release-history), fixed `17.14.2` Build Tools URL `https://download.visualstudio.microsoft.com/download/pr/d99c7868-44a2-4254-9861-78e21c19bd34/fa923c074d0a62d965f4dac9020924afbfe452c6ee29b294e227acd1913c0452/vs_BuildTools.exe` | 4,456,384 bytes; `fa923c074d0a62d965f4dac9020924afbfe452c6ee29b294e227acd1913c0452`; PE product `17.14.2`, file `17.14.36121.58`; Authenticode `Valid`. |
| Visual Studio fixed 17.14.2 catalog | Microsoft payload URL `https://download.visualstudio.microsoft.com/download/pr/d99c7868-44a2-4254-9861-78e21c19bd34/4012313ecf8c286176d92d02dfa78a183c0366b497e735062dd52ab9481a6a00/VisualStudio.vsman` | 18,463,968 bytes; local SHA-256 `6274b4b7b4e5d7dd1ed147fb21a898fb1181fa0ed13e785472b06ef6e004fe6d`; manifest identity `VisualStudio/17.14.2+36121.58`, embedded signature timestamp `2025-05-21T10:00:23`. |
| Windows SDK 26100 initial servicing installer | [Microsoft SDK archive](https://learn.microsoft.com/en-us/windows/apps/windows-sdk/downloads-archive), `10.0.26100.1742` link `https://go.microsoft.com/fwlink/?linkid=2286561`, resolved Microsoft URL `https://download.microsoft.com/download/e/b/3/eb320eb1-b21e-4e6e-899e-d6aec552ecb0/KIT_BUNDLE_WINDOWSSDK_MEDIACREATION/winsdksetup.exe` | 1,446,968 bytes; `a8e6b6cc2dcec9fdd4c35553a4cbf288c9ce5e4761d7a2762f06a3a95f1e530d`; PE product/file `10.1.26100.1742`. This is a setup bootstrapper, not the installed payload size. |

The LLVM GitHub API does not publish a digest for either Windows binary. The
installer's completed download was hashed locally and its byte count matches
the API metadata. A third-party package page reports the same installer
SHA-256, but it is not treated as primary evidence. The detached signature's
issuer key ID is `0FC3042E345AD05D`; the official LLVM key bundle is retained
as `llvm-release-keys.asc`. This host has no `gpg`, `gpgv`, or other OpenPGP
verifier, so the signature was not accepted as verified and no global keyring
was touched. A later verification must use an explicit worktree-local
`--homedir` and the official key bundle; importing a key from a third party is
not sufficient.

Both Microsoft bootstrapper executables passed the built-in
`Get-AuthenticodeSignature` check:

* `vs_BuildTools-17.14.2.exe`: `Valid`, Microsoft Corporation signer
  thumbprint `245D262748012A4FE6CE8BA6C951A4C4AFBC3E5D`, Microsoft Time-Stamp
  Service certificate thumbprint
  `7CEFADAB3D341DEC89C309075BD6480529090244`;
* `winsdksetup-10.0.26100.1742.exe`: `Valid`, Microsoft Corporation signer
  thumbprint `573EF451A68C33FB904346D44551BEF3BB5BBF68`, Microsoft Time-Stamp
  Service certificate thumbprint
  `89DB1EDC41F8E946C909F1418872D3829261248F`.

These are signature-status and timestamp-certificate results, not permission
to execute either file.

The VS and SDK bootstrapper byte counts are real downloads, not estimates of
the installed footprint. No Visual Studio layout or SDK installation was run,
so claiming a payload/install size from an invented estimate would be unsafe.
The first permitted acquisition step should use the VS layout manifest to
record package byte totals before any installation approval.

## Immutable Visual Studio pin and exact component mapping

The Microsoft release-history table distinguishes fixed `17.14.2` from the
evergreen `https://aka.ms/vs/17/release/channel` URL. The downloaded file is
the fixed Build Tools link for Current `17.14.2`, build `17.14.36121.58`, and
its Authenticode product version matches that entry. Its official catalog was
read without running setup: the manifest identifies
`VisualStudio/17.14.2+36121.58`, MSVC package family `14.44.35207`, and the
26100 SDK package below. The evergreen channel currently advertises a later
17.14 servicing release and must not be used for this pin.

The source-required directory names (`14.44.35207` and `10.0.26100.0`) are
now present in the fixed catalog. The installed paths must still be checked
after installation; silently accepting later servicing package versions for
the same IDs would be incorrect.

For concrete size/version evidence, I read the fixed 17.14.2 catalog and the
public evergreen 17.14.46
`VisualStudio.vsman` without running setup. It is 17,957,816 bytes with
SHA-256
`dc30f7245f09744e1feaa15f122a6971280e9b72dd1090ce829213510bea0372`.
The fixed catalog contains the exact source-required entries:

* `Microsoft.VC.14.44.17.14.Tools.HostX64.TargetX64.base`, version
  `14.44.35207`, 26,640,103 payload bytes and 62,420,277 target-drive bytes;
* `Win11SDK_10.0.26100`, version `10.0.26100.9`, 521,196,609 payload bytes;
* component `Microsoft.VisualStudio.Component.Windows11SDK.26100`, catalog
  version `17.14.36101.25`, depending on that SDK package.

Following the dependency names from both selected components through the same
fixed catalog (deduplicating package identity plus payload file names) gives
420 package records, 1,355,157,065 downloaded payload bytes, and
2,496,303,589 target-drive bytes where the manifest exposes an install-size
field. This is a manifest-derived upper-bound estimate for the selected
component closure, not a claim that setup has been run; packages with no
manifest install-size field are excluded from the target-drive sum.

The fixed catalog file is 18,463,968 bytes locally (SHA-256
`6274b4b7b4e5d7dd1ed147fb21a898fb1181fa0ed13e785472b06ef6e004fe6d`) and
contains an embedded Microsoft signature timestamped `2025-05-21T10:00:23`.
Its signed bootstrapper passed Authenticode; no separate JSON-signature
verifier was available.
That manifest currently resolves the same component ID to component version
`17.14.36510.44`, the x64 MSVC tool payload
`Microsoft.VC.14.44.17.14.Tools.HostX64.TargetX64.base` version
`14.44.35230` (26,662,736 downloaded bytes, 62,398,045 target-drive bytes),
and `Win11SDK_10.0.26100` version `10.0.26100.18` (536,078,977 payload
bytes). These are actual manifest values but are **not** the required fixed
catalog: the channel itself is now 17.14.46 and must not be substituted for
the source's 14.44.35207 family.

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
vs_BuildTools-17.14.2.exe --layout <WORKTREE>\\target\\windows-cpu-build-cache\\vs-layout --lang en-US --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.26100 --wait
```

The [Microsoft command-line documentation](https://learn.microsoft.com/en-us/visualstudio/install/use-command-line-parameters-to-install-visual-studio)
defines `--layout`, repeated `--add`, `--lang`, and `--wait`. `--noWeb` may
be added only when the layout has been verified complete. A layout is not an
installed compiler and does not satisfy the build by itself.

If the user later approves the required global installation, the exact
reviewed command is:

```text
vs_BuildTools-17.14.2.exe --quiet --wait --norestart --installPath "C:\\Program Files\\Microsoft Visual Studio\\2022\\BuildTools" --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64 --add Microsoft.VisualStudio.Component.Windows11SDK.26100 --lang en-US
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

* Verify the completed LLVM installer (or the portable archive) with its
  detached signature using a worktree-local OpenPGP verifier and the official
  key bundle (the local installer SHA-256 and official byte count already
  match).
* Preserve the fixed `17.14.2` catalog and component selections when setup is
  approved; do not substitute the later package versions shown by the
  evergreen catalog. No layout/install was run.
* Obtain user approval for the explicitly global Visual Studio installation,
  elevation, and any reboot required by return code 3010.
* After installation, verify the exact MSVC/SDK directory revisions rather
  than assuming the catalog servicing versions preserve the pinned paths.
* The separate Python-free repository/loading proof and selected CPU build
  gate remain active; this document does not close them.

