@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "B=h3_cpp\build"
set "D=work\upstream\sdrelease\bin"
set "M=models\MiniMax-H3\FL2VA"
set "BAD="
for %%T in (ops41 ops42 run_fast guard41 guard42 decode41 dit42 check_fl2va repack_qkv) do call :need "%B%\%%T.exe"
for %%G in (ops41_cond ops41_10 ops41_20 ops42_10) do call :need "h3_cpp\%%G.dgl"
if defined BAD exit /b 2
"%B%\ops41.exe" --help || exit /b 1
"%B%\ops42.exe" --help || exit /b 1
if /i "%~1"=="--build-only" (echo Build smoke check passed. & exit /b 0)
set "FF=tools\ffmpeg.exe"
if not "%~1"=="" set "FF=%~1"
if not exist output\ (echo Missing output directory. & set "BAD=1")
if not exist "%FF%" (echo Missing FFmpeg: "%FF%" & set "BAD=1")
for %%T in (sd-cli.exe stable-diffusion.dll ggml.dll ggml-base.dll ggml-cuda.dll) do call :need "%D%\%%T"
call :need "%M%\text_encoder\model.safetensors.index.json"
call :need "%M%\text_encoder\model-00001-of-00014.safetensors" 4932328944
call :need "%M%\text_encoder\model-00002-of-00014.safetensors" 4875990528
call :need "%M%\text_encoder\model-00003-of-00014.safetensors" 4875990552
call :need "%M%\text_encoder\model-00004-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00005-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00006-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00007-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00008-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00009-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00010-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00011-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00012-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00013-of-00014.safetensors" 4875990584
call :need "%M%\text_encoder\model-00014-of-00014.safetensors" 3270697008
call :need "%M%\video_vae\model.safetensors" 10415548320
call :need "%B%\fl2va_dit_q6k_q8.gguf" 31330787200
if defined BAD (echo Missing or mismatched files. See README.md. & exit /b 2)
set "ID=preflight_%RANDOM%_%RANDOM%"
"%B%\ops41.exe" %ID% --stage check --ffmpeg "%FF%" || exit /b 1
"%B%\ops42.exe" %ID% --stage check --ffmpeg "%FF%" || exit /b 1
echo File and graph checks passed. This is not inference or a QKV layout check.
exit /b 0
:need
if not exist "%~1" (echo Missing: %~1 & set "BAD=1" & exit /b 0)
if "%~z1"=="0" (echo Empty: %~1 & set "BAD=1")
if not "%~2"=="" if not "%~z1"=="%~2" (echo Size mismatch: %~1 & set "BAD=1")
exit /b 0
