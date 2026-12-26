import numpy as np
import pycolmap
import torch


def get_points_camera_from_colmap_image(img: pycolmap.Image, reconstruction: pycolmap.Reconstruction) -> torch.Tensor:
    p2ds = img.get_valid_points2D()
    if len(p2ds) == 0:
        return torch.zeros((1, 0, 3), dtype=torch.float32)

    xyz_world = np.array([reconstruction.points3D[p2d.point3D_id].xyz for p2d in p2ds])

    # COLMAP OpenCV convention: z is always positive
    pose = img.cam_from_world
    xyz = pose.rotation.matrix() @ xyz_world.T + pose.translation[:, None]

    # Mean reprojection error in image space
    errors = np.array([reconstruction.points3D[p2d.point3D_id].error for p2d in p2ds])

    # Number of frames in which each frame is visible
    n_visible = np.array([reconstruction.points3D[p2d.point3D_id].track.length() for p2d in p2ds])

    idx = np.where(
        (errors <= 2.0)  # Ignore points with reprojection greater than 2 px
        & (n_visible >= 3)  # Only consider points that are visible in more than 3 images
    )[0]
    cam_coords = torch.from_numpy(xyz[:, idx]).float()
    return cam_coords.T.unsqueeze(0)
