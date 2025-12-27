# PyInstaller hook for pvrecorder
# Ensures native binaries like libpv_recorder.dll are bundled into the frozen app.

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

binaries = collect_dynamic_libs("pvrecorder")
datas = collect_data_files("pvrecorder")
