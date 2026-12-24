# Experimental RX 7900 XTX kernels

The build stages this plugin in `experimental_home/kernels`. Release packaging excludes it.
Use it only in a test home ahead of `libr3d-bc`. No production layout depends on it.

The 17 DeepSeek and GGML rows come from the upstream descriptor tables.
The wide IQ8R multi-projection row supplies the experimental rad0109 caller.
Both XTX plugins build the same K-parallel templates. Only this plugin registers
the wide multi-projection launcher. The existing gfx11 compatibility headers
are restricted to the transferred units.

List each row in `rows.toml` with its active plan or a reason to hold it.
The component test checks the embedded plugin name, exact row membership
and the original row descriptors in `row_answers.json`. When promoting a
row, move its source and descriptor to the production plugin and remove its
entry here.
