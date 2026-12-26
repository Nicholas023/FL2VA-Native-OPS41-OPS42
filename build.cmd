@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if not defined H3_VCVARS set "H3_VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%H3_VCVARS%" (echo Set H3_VCVARS to the x64 vcvars64.bat path. & exit /b 1)
call "%H3_VCVARS%"
if errorlevel 1 exit /b 1
if not defined H3_CUDA set "H3_CUDA=%CUDA_PATH_V12_6%"
if not defined H3_CUDA set "H3_CUDA=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if not exist "%H3_CUDA%\bin\nvcc.exe" (echo Set H3_CUDA to the CUDA 12.6 root. & exit /b 1)
set "PATH=%H3_CUDA%\bin;%PATH%"
if not defined H3_ARCH set "H3_ARCH=sm_86"
if not exist output mkdir output || exit /b 1
if not exist h3_cpp\build mkdir h3_cpp\build || exit /b 1
pushd h3_cpp\build || exit /b 1
set "CXX=cl /nologo /std:c++17 /EHsc /O2 /utf-8 /W4"
echo [1/3] Building launchers, monitors and optional weight tools...
for %%T in (ops41 ops42 run_fast guard41 guard42 check_fl2va repack_qkv) do (
  %CXX% /Fe:%%T.exe ..\src\%%T.cpp /link psapi.lib
  if errorlevel 1 goto bad
)
echo [2/3] Building CUDA video decoder...
"%H3_CUDA%\bin\nvcc.exe" -std=c++17 -O3 -arch=%H3_ARCH% -Xcompiler /EHsc ..\src\decode41.cu -o decode41.exe -lcublas
if errorlevel 1 goto bad
echo [3/3] Building CUDA denoiser...
"%H3_CUDA%\bin\nvcc.exe" -std=c++17 -O3 -arch=%H3_ARCH% -Xcompiler /EHsc ..\src\dit42.cu -o dit42.exe -lcublas -lcublasLt
if errorlevel 1 goto bad
popd
echo Build complete. No weights were read or created.
exit /b 0
:bad
popd
echo Build failed. Do not use partial outputs.
exit /b 1
