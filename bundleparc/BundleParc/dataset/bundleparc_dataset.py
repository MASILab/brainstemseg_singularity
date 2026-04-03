import numpy as np
import json

from h5py import File

from monai.transforms import (
    RandAffineD,
    RandFlipD, Rand3DElasticD, RandZoomD, RandSimulateLowResolutionD,
    RandGaussianNoise)
from torch.utils.data import Dataset

from BundleParc.dataset.transforms import RandDownSampleFODFOrderD, RandDownSamplePeaksD


class BundleParcDataset(Dataset):
    """Dataset for FODF / PEAKS volumes stored in a HDF5 file."""

    def __init__(
        self,
        file_path: str,
        config_file: str,
        bundles: list = [],
        is_test: bool = False
    ):
        """
        Parameters
        ----------
        file_path : str
            Path to the HDF5 file.
        config_file : str
            splits.json path (train/valid/test subject IDs).
        bundles : list
            Bundle names used for the prompt vector.
        is_test : bool
            If True, disables data augmentation.
        """
        self.file_path = file_path
        self.config_file = config_file
        self.normalize = True
        self.is_test = is_test
        self.bundles = bundles

        # Constant for transforming angles to radians
        pi_4 = np.pi / 4

        # ---- Spatial augmentations (same as original BundleParc code) ----
        self.flip = RandFlipD(
            keys=["image", "label", "mask"], prob=0.2, spatial_axis=0)

        # Transform to simulate elastic deformations.
        # NOTE: In the original BundleParc code this exists but is NOT used
        # (commented out in __getitem__) because it can be very memory hungry.
        self.elastic = Rand3DElasticD(
            keys=["image", "label", "mask"],
            sigma_range=[90, 120],
            magnitude_range=[9, 11],
            prob=0.2)

        # Transform to simulate affine transformations (rotations/translations)
        self.affine = RandAffineD(
            keys=["image", "label", "mask"],
            mode=['bilinear', 'nearest', 'nearest'],
            rotate_range=pi_4,
            translate_range=5, prob=0.2)

        # Transform to simulate zooming
        self.zoom = RandZoomD(
            keys=["image", "label", "mask"], min_zoom=0.9, max_zoom=1.5,
            mode=['area', 'nearest-exact', 'nearest-exact'],
            prob=0.2)

        # Transform to simulate low resolution by downsampling and upsampling
        self.resize = RandSimulateLowResolutionD(
            keys=["image", "label", "mask"], zoom_range=(0.5, 1),
            upsample_mode='nearest',
            downsample_mode='nearest',
            align_corners=None,  # must be none instead of False
            prob=0.2)

        # ---- Intensity/channel augmentations ----
        self.gaussian = RandGaussianNoise(mean=0, std=0.05, prob=0.2)

        # SH-FOD downsample (45ch) used by BundleParc
        self.fod_down = RandDownSampleFODFOrderD(prob=0.2)

        # PEAKS downsample (9ch): randomly keep 1/2/3 peaks (3/6/9 ch) by zeroing
        self.peaks_down = RandDownSamplePeaksD(prob=0.2, keep_nb_peaks=(1, 2, 3))

        self.bundle_ids, self.train_idx, self.val_idx, self.test_idx = self._compute_length(self.config_file)

        self.bundle_set = self.bundles
        print(f'Bundles are {self.bundle_set}')

    def _get_indices(self):
        return self.train_idx, self.val_idx, self.test_idx

    def _compute_length(self, config_file):
        bundle_ids = []
        train_idx, val_idx, test_idx = [], [], []
        with File(self.file_path, 'r') as f:
            with open(config_file, 'r') as g:
                config = json.load(g)

                train_split = config['train']
                val_split = config['valid']
                test_split = config['test']

                total_idx = 0
                for _, subject_id in enumerate(f.keys()):
                    bundles = self.f[subject_id]['bundles'].keys()
                    for _, b in enumerate(bundles):
                        bundle_ids.append((subject_id, b))

                        if subject_id in train_split:
                            train_idx.append(total_idx)
                        elif subject_id in val_split:
                            val_idx.append(total_idx)
                        elif subject_id in test_split:
                            test_idx.append(total_idx)

                        total_idx += 1

        return bundle_ids, train_idx, val_idx, test_idx

    @property
    def f(self):
        if not hasattr(self, 'archive'):
            self.archive = File(self.file_path, 'r')
        return self.archive

    def _get_datum(self, i):
        s, b = self.bundle_ids[i]
        return s, b

    def __getitem__(self, i):
        s, b = self._get_datum(i)

        # Randomly select one input variant (multi-FOD or multi-PEAKS)
        fodf_keys = [k for k in self.f[s].keys() if k.startswith('fodf')]
        k = np.random.choice(fodf_keys)
        fodf_data = np.asarray(self.f[s][k]).astype(np.float32)

        bundle_labels = np.asarray(self.f[s]['bundles'][f'{b}']['labels'])[None, ...].astype(np.float32)

        bundle_mask = bundle_labels > 0
        bundle_labels[bundle_mask] += 1

        # Bundle prompt (one-hot)
        b_for_prompt = b[:-4] if b.endswith('.nii') else b
        bundle_id = self.bundle_set.index(b_for_prompt)
        bundle_onehot = np.zeros((len(self.bundle_set)), dtype=np.float32)
        bundle_onehot[bundle_id] = 1.
        prompt_data = bundle_onehot

        # Normalize per-sample
        if self.normalize:
            mean = np.mean(fodf_data)
            std = np.std(fodf_data)
            fodf_data = (fodf_data - mean) / std

        data_dict = {
            'image': fodf_data, 'label': bundle_labels,
            'mask': bundle_mask
        }

        # Spatial transforms (train only)
        if not self.is_test:
            data_dict = self.flip(data_dict)
            # data_dict = self.elastic(data_dict)  # NOTE: disabled in original code
            data_dict = self.affine(data_dict)
            data_dict = self.zoom(data_dict)
            data_dict = self.resize(data_dict)

        fodf_data, bundle_labels, bundle_mask = (
            data_dict['image'],
            data_dict['label'],
            (data_dict['mask'] > 0.5).astype(bool))

        bundle_labels *= bundle_mask

        # Intensity/channel transforms (train only)
        if not self.is_test:
            fodf_data = self.gaussian(fodf_data)

            # Decide which "angular downsampling" to apply based on channel count
            if int(fodf_data.shape[0]) == 9:
                # TractSeg-style PEAKS: randomly keep 1/2/3 peaks
                fodf_data = self.peaks_down(fodf_data)
            else:
                # SH FODF: random SH-order cutoff
                fodf_data = self.fod_down(fodf_data)

        return fodf_data, prompt_data, bundle_labels

    def __del__(self):
        if hasattr(self, 'f'):
            self.f.close()

    def __len__(self):
        return len(self.bundle_ids)
