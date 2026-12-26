# data/

`allen_human_ephys_features.csv`: electrophysiology features of 413 human neurons from the Allen Institute Cell Types Database
(https://celltypes.brain-map.org/), obtained with `CellTypesCache.get_ephys_features()` of the AllenSDK and restricted to human cells.
The model uses three columns: `vrest` (mV), `tau` (ms) and `threshold_v_long_square` (mV); `ri` is used only for the conductance conversion.

**Terms.** The Allen Institute makes these data available under its Terms of Use (https://alleninstitute.org/terms-of-use/),
which require non-commercial use and compliance with its Citation Policy (https://alleninstitute.org/citation-policy/).
Cite the database as the Allen Brain Map knowledge base specifies for this dataset. This file is NOT covered by the MIT licence of the code.
If you are unsure whether the file may be redistributed, delete it and download the features again with the AllenSDK.
