# XTX vision quantisation

The build unit names had_quant_act_fp8.hip at its existing location in the component root.
RadAddPlugin.cmake uses the relative path to compute -cuid, so moving the file changes the compilation unit ID.
The MoE table in wfmt_rows.cpp also calls its launcher.
