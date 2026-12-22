"""Fourier transform profilometry (FTP) baseline.

Classic single-frame demodulation in three steps:
    1. Fourier transform the fringe image.
    2. Window: band-pass a Gaussian around the +f0 carrier order.
    3. Inverse transform, then phi = atan2(Im, Re) - carrier.

The carrier is the known vertical spatial frequency f0 = 21/960 (see the fringe
model in the paper). No ground truth is used to produce the phase; the test
sample's wrapped_phase.mat is read only to score.

Evaluated on the same test split and with the same wrap-robust phase MAE as the
network, so the two are directly comparable in the phase domain.
"""

import os
import numpy as np
import scipy.io as sio
from PIL import Image

ROOT = "fpp-ml-bench/fpp_synthetic_dataset"
TEST_DIR = "fpp-ml-bench/training_datasets/training_data_depth_individual_normalized/test/fringe"
F0 = 21.0 / 960.0
H = W = 960


def wrap(p):
    return np.arctan2(np.sin(p), np.cos(p))


def ftp_phase(img, f0=F0, sigma=6.0):
    """Wrapped object phase from one fringe via Fourier transform profilometry."""
    # 1. Fourier transform
    F = np.fft.fftshift(np.fft.fft2(img))

    # 2. Window: Gaussian band-pass centred on the +f0 carrier order (vertical)
    cy, cx = H // 2, W // 2
    ky = cy + int(round(f0 * H))          # carrier order along y
    yy, xx = np.mgrid[0:H, 0:W]
    win = np.exp(-((yy - ky) ** 2 + (xx - cx) ** 2) / (2.0 * sigma ** 2))

    # 3. Inverse transform of the isolated carrier lobe
    analytic = np.fft.ifft2(np.fft.ifftshift(F * win))

    # phase = arg(analytic); remove the known carrier to get the object phase
    carrier = 2.0 * np.pi * f0 * np.arange(H).reshape(H, 1)
    return wrap(np.angle(analytic) - carrier)


def phase_mae(phi_pred, phi_gt, mask=None):
    d = np.arccos(np.clip(np.cos(phi_pred - phi_gt), -1.0, 1.0))
    if mask is None:
        return d.mean()
    return d[mask].mean()


def main():
    carrier = 2.0 * np.pi * F0 * np.arange(H).reshape(H, 1) * np.ones((1, W))
    files = sorted(os.listdir(TEST_DIR))
    fg, allp = [], []
    for f in files:
        obj, ang = f.rsplit("_", 1)
        ang = ang.split(".")[0]
        d = os.path.join(ROOT, obj, ang)
        img = np.array(Image.open(os.path.join(TEST_DIR, f)).convert("L"), np.float32) / 255.0

        phi = ftp_phase(img)

        wp = sio.loadmat(os.path.join(d, "wrapped_phase.mat"))["wph"].astype(np.float64)
        phi_gt = wrap(wp - carrier)
        m = np.loadtxt(os.path.join(d, "mask.csv"), delimiter=",") > 0
        if m.sum() < 100:
            m = np.ones_like(m, dtype=bool)

        # FTP has an unknown global phase offset; remove its circular mean (leak-free)
        off = np.arctan2(np.sin(wrap(phi - phi_gt)[m]).mean(),
                         np.cos(wrap(phi - phi_gt)[m]).mean())
        phi = wrap(phi - off)

        fg.append(phase_mae(phi, phi_gt, m))
        allp.append(phase_mae(phi, phi_gt, None))
        print(f"{f:32s}  FG {fg[-1]:.4f}  ALL {allp[-1]:.4f}")

    print(f"\nFTP over {len(files)} test images:")
    print(f"  FG  MAE = {np.mean(fg):.4f} +/- {np.std(fg):.4f} rad")
    print(f"  ALL MAE = {np.mean(allp):.4f} +/- {np.std(allp):.4f} rad")


if __name__ == "__main__":
    main()
