import numpy as np

from monai.transforms import RandomizableTransform


class RandDownSampleFODFOrderD(RandomizableTransform):
    """
    Randomly downsample the number of coefficients describing
    FODFs. Presumes the volume has 45 coefficients (SH order 8)
    and downsamples to 6, 15, 28 or 45 (order 2, 4, 6 or 8).
    "Downsampling" occurs by padding the truncated volume with 0.
    """

    def randomize(self):
        """Select the SH order."""
        super().randomize(None)
        self._nb_coeff = self.R.choice([6, 15, 28, 45])

    def __call__(self, img):
        """Downsample the volume.

        Parameters
        ----------
        img: np.ndarray
            The input FODF volume, expected shape (C, X, Y, Z).

        Returns
        -------
        img: np.ndarray
            The downsampled (in terms of coeffs.) FODF volume.
        """
        self.randomize()
        if self._do_transform:
            img[self._nb_coeff:] = 0.
        return np.ascontiguousarray(img)


class RandDownSamplePeaksD(RandomizableTransform):
    """
    Randomly "downsample" fODF PEAKS channels by zeroing out the
    2nd and/or 3rd peak, while keeping the tensor shape fixed.

    This is the PEAKS analogue of RandDownSampleFODFOrderD:
      - TractSeg-style PEAKS have 3 peaks per voxel, each a 3-vector,
        so channels = 9: [p1x,p1y,p1z, p2x,p2y,p2z, p3x,p3y,p3z]
      - We randomly keep the first 1, 2, or 3 peaks (3/6/9 channels)
        and set the remaining channels to 0.

    Notes
    -----
    * This transform is intended for inputs shaped (C, X, Y, Z).
    * It is safe to call on non-9-channel inputs: it will be a no-op.
    """

    def __init__(self, prob: float = 0.2, keep_nb_peaks=(1, 2, 3)):
        super().__init__(prob=prob)
        self.keep_nb_peaks = tuple(int(x) for x in keep_nb_peaks)

    def randomize(self):
        super().randomize(None)
        self._keep_peaks = int(self.R.choice(self.keep_nb_peaks))

    def __call__(self, img: np.ndarray) -> np.ndarray:
        self.randomize()

        if img.ndim < 1:
            return np.ascontiguousarray(img)

        # Only meaningful for TractSeg-style 9-channel peaks.
        c = int(img.shape[0])
        if c != 9:
            return np.ascontiguousarray(img)

        if self._do_transform:
            keep_ch = int(self._keep_peaks) * 3  # 1->3, 2->6, 3->9
            if keep_ch < c:
                img[keep_ch:] = 0.

        return np.ascontiguousarray(img)
