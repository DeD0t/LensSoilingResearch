# LensSoilingDataset

Mode: **research**. Sources: 120; sequences: 360; image-mask pairs: 8640.

Each source supplies a clean clip plus two procedurally contaminated clips. Binary masks (0/255) are derived from alpha >= configured threshold. Contamination is fixed in camera coordinates. Decoded SDR RGB is treated as sRGB for numerical linearization. These masks label simulated influence, not independently measured real opacity.

The source-level split was frozen before generation. Metadata and fields are available for evaluation; inference must use observed images only, with no clean references, masks, generation parameters or future frames. Neighboring frames are dependent observations.

Original video attribution and terms remain in sources.csv. Cropping, temporal sampling and simulated contamination are modifications. Do not publish fixture data as research. Do not blanket-relicense third-party source imagery. Review all source rights and privacy before publishing; cite the actual dataset release URL in the paper.
