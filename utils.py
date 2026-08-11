import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import label
from skimage import io
from sklearn.metrics import confusion_matrix
from torch.autograd import Variable
from torchvision.utils import make_grid

# Parameters
WINDOW_SIZE = (256, 256)  # Patch size

STRIDE = 32  # Stride for testing
IN_CHANNELS = 3  # Number of input channels (e.g. RGB)
BATCH_SIZE = 32  # Number of samples in a mini-batch
CACHE = True  # Store the dataset in-memory

MODEL = "BASeg"

MODE = "Train"
# MODE = 'Test'

train_ids = []  # name of images in dataset
test_ids = []
Stride_Size = 128
LABELS = ["background", "building", "road"]
N_CLASSES = len(LABELS)  # Number of classes
WEIGHTS = torch.tensor([1, 1, 1, 1, 1, 1, 1], dtype=torch.float)  # Adjust weights here
MAIN_FOLDER = ""  # Your folder
DATA_FOLDER = MAIN_FOLDER + "images_png/{}.png"
LABEL_FOLDER = MAIN_FOLDER + "masks_png/{}.png"
palette = {
    0: (0, 0, 0),  # background (black)
    1: (255, 255, 255),  # building
    2: (0, 0, 255),  # road
}
invert_palette = {v: k for k, v in palette.items()}


def convert_to_color(arr_2d, palette=palette):
    """Numeric labels to RGB-color encoding"""
    arr_3d = np.zeros((arr_2d.shape[0], arr_2d.shape[1], 3), dtype=np.uint8)

    for c, i in palette.items():
        m = arr_2d == c
        arr_3d[m] = i

    return arr_3d


def convert_from_color(arr_3d, palette=invert_palette):
    """RGB-color encoding to grayscale labels"""
    arr_2d = np.zeros((arr_3d.shape[0], arr_3d.shape[1]), dtype=np.uint8)

    for c, i in palette.items():
        m = np.all(arr_3d == np.array(c).reshape(1, 1, 3), axis=2)
        arr_2d[m] = i

    return arr_2d


def save_img(tensor, name):
    tensor = tensor.cpu().permute((1, 0, 2, 3))
    im = make_grid(tensor, normalize=True, scale_each=True, nrow=8, padding=2).permute(
        (1, 2, 0)
    )
    im = (im.data.numpy() * 255.0).astype(np.uint8)
    Image.fromarray(im).save(name + ".jpg")


class dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        ids,
        cache=False,
        augmentation=True,
    ):
        super(dataset, self).__init__()

        self.augmentation = augmentation
        self.cache = cache

        # List of files
        self.data_files = [DATA_FOLDER.format(id) for id in ids]
        self.label_files = [LABEL_FOLDER.format(id) for id in ids]

        # Sanity check : raise an error if some files do not exist
        for f in self.data_files + self.label_files:
            if not os.path.isfile(f):
                raise KeyError("{} is not a file !".format(f))

        # Initialize cache dicts
        self.data_cache_ = {}
        self.label_cache_ = {}

    def __len__(self):
        return BATCH_SIZE * 100

    @classmethod
    def data_augmentation(cls, *arrays, flip=True, mirror=True):
        will_flip, will_mirror = False, False
        if flip and random.random() < 0.5:
            will_flip = True
        if mirror and random.random() < 0.5:
            will_mirror = True

        results = []
        for array in arrays:
            if will_flip:
                if len(array.shape) == 2:
                    array = array[::-1, :]
                else:
                    array = array[:, ::-1, :]
            if will_mirror:
                if len(array.shape) == 2:
                    array = array[:, ::-1]
                else:
                    array = array[:, :, ::-1]
            results.append(np.copy(array))

        return tuple(results)

    def __getitem__(self, i):
        # Pick a random image
        random_idx = random.randint(0, len(self.data_files) - 1)

        # Load and normalize data
        if random_idx in self.data_cache_:
            data = self.data_cache_[random_idx]
        else:
            data = io.imread(self.data_files[random_idx])
            data = cv2.resize(data, (512, 512), interpolation=cv2.INTER_LINEAR)
            data = 1 / 255 * np.asarray(data.transpose((2, 0, 1)), dtype="float32")
            if self.cache:
                self.data_cache_[random_idx] = data

        # Load label
        if random_idx in self.label_cache_:
            label = self.label_cache_[random_idx]
        else:
            label = (
                np.asarray(io.imread(self.label_files[random_idx]), dtype="int64") - 1
            )
        label = cv2.resize(label, (512, 512), interpolation=cv2.INTER_NEAREST)
        if self.cache:
            self.label_cache_[random_idx] = label

        # Apply augmentation on full image
        data, label = self.data_augmentation(data, label)

        # Return tensors
        return (data, torch.from_numpy(data), torch.from_numpy(label))


def get_random_pos(img, window_shape):
    """Extract of 2D random patch of shape window_shape in the image"""
    w, h = window_shape
    W, H = img.shape[-2:]
    x1 = random.randint(0, W - w - 1)
    x2 = x1 + w
    y1 = random.randint(0, H - h - 1)
    y2 = y1 + h
    return x1, x2, y1, y2


class CrossEntropy2d_ignore(nn.Module):

    def __init__(self, size_average=True, ignore_label=255):
        super(CrossEntropy2d_ignore, self).__init__()
        self.size_average = size_average
        self.ignore_label = ignore_label

    def forward(self, predict, target, weight=None):
        """
        Args:
            predict:(n, c, h, w)
            target:(n, h, w)
            weight (Tensor, optional): a manual rescaling weight given to each class.
                                       If given, has to be a Tensor of size "nclasses"
        """
        assert not target.requires_grad
        assert predict.dim() == 4
        assert target.dim() == 3
        assert predict.size(0) == target.size(0), "{0} vs {1} ".format(
            predict.size(0), target.size(0)
        )
        assert predict.size(2) == target.size(1), "{0} vs {1} ".format(
            predict.size(2), target.size(1)
        )
        assert predict.size(3) == target.size(2), "{0} vs {1} ".format(
            predict.size(3), target.size(3)
        )
        n, c, h, w = predict.size()
        target_mask = (target >= 0) * (target != self.ignore_label)
        target = target[target_mask]
        if not target.data.dim():
            return Variable(torch.zeros(1))
        predict = predict.transpose(1, 2).transpose(2, 3).contiguous()
        predict = predict[target_mask.view(n, h, w, 1).repeat(1, 1, 1, c)].view(-1, c)
        loss = F.cross_entropy(
            predict, target, weight=weight, size_average=self.size_average
        )
        return loss


class AngleLoss(nn.Module):
    """Penalize unoriented boundary-angle disagreement per semantic class."""

    def __init__(self, classes, ignore_label=255):
        super().__init__()
        self.ignore_label = ignore_label
        self.classes = classes  # e.g. [1, 3]

    def forward(self, predict, target):
        """
        Args:
            predict: logits tensor (n, C, H, W)
            target:  label tensor (n, H, W)
        Returns:
            scalar angle consistency loss over boundaries for selected classes
        """
        n, C, H, W = predict.shape
        probs = F.softmax(predict, dim=1)

        batch_losses = []

        for i in range(n):
            sample_losses = []

            valid_mask = target[i] != self.ignore_label

            for cls in self.classes:
                # GT mask for this class
                gt_mask = (
                    ((target[i] == cls) & valid_mask).cpu().numpy().astype(np.uint8)
                )

                gt_edges = cv2.Canny(gt_mask * 255, 100, 200) > 0
                if gt_edges.sum() == 0:
                    continue

                gt_edges_tensor = torch.from_numpy(gt_edges).to(predict.device)

                gt_mask_t = torch.from_numpy(gt_mask).float().to(predict.device)

                # GT gradients
                grad_x_gt = F.pad(gt_mask_t[:, 1:] - gt_mask_t[:, :-1], (0, 1))
                grad_y_gt = F.pad(gt_mask_t[1:, :] - gt_mask_t[:-1, :], (0, 0, 0, 1))
                theta_gt = torch.atan2(grad_y_gt, grad_x_gt + 1e-6)

                # Predicted probability map
                pred_map = probs[i, cls]

                grad_x_pred = F.pad(pred_map[:, 1:] - pred_map[:, :-1], (0, 1))
                grad_y_pred = F.pad(pred_map[1:, :] - pred_map[:-1, :], (0, 0, 0, 1))
                theta_pred = torch.atan2(grad_y_pred, grad_x_pred + 1e-6)

                # The absolute cosine makes orientations separated by pi
                # equivalent and avoids signed/wrap-around angle differences.
                cosine_similarity = torch.abs(torch.cos(theta_gt - theta_pred))
                cosine_similarity_valid = cosine_similarity[gt_edges_tensor]
                if cosine_similarity_valid.numel() == 0:
                    continue

                # divide by number of selected classes, not total classes
                loss_cls = (1 - cosine_similarity_valid).mean() / len(self.classes)
                sample_losses.append(loss_cls)

            if sample_losses:
                batch_losses.append(torch.stack(sample_losses).mean())

        if not batch_losses:
            return torch.tensor(0.0, device=predict.device, requires_grad=True)

        return torch.stack(batch_losses).mean()


class MahalanobisDistanceBoundaryLoss(nn.Module):
    """Cross-entropy weighted by a region-wise Mahalanobis boundary prior."""

    def __init__(self, size_average=True, ignore_label=255, gamma=5.0):
        super().__init__()
        self.size_average = size_average
        self.ignore_label = ignore_label
        self.gamma = gamma

    def compute_phi(self, target_np):
        H, W = target_np.shape
        n_dims = 2
        phi_map = np.zeros((H, W), dtype=np.float32)

        coords = np.stack(
            np.meshgrid(np.arange(H), np.arange(W), indexing="ij"), axis=-1
        )

        valid_mask = target_np != self.ignore_label
        classes = np.unique(target_np[valid_mask])

        for cls in classes:
            class_mask = (target_np == cls) & valid_mask
            if not np.any(class_mask):
                continue

            labeled_regions, num_regions = label(class_mask)

            for region_id in range(1, num_regions + 1):
                region_mask = labeled_regions == region_id
                if not np.any(region_mask):
                    continue

                points = coords[region_mask]

                if len(points) == 1:
                    phi_map[region_mask] = 0.0
                    continue
                elif len(points) == 2:
                    mu = np.mean(points, axis=0)
                    cov = np.eye(n_dims, dtype=np.float32) * 1e-5
                else:
                    mu = np.mean(points, axis=0)
                    cov = np.cov(points, rowvar=False) + np.eye(n_dims) * 1e-5

                inv_cov = np.linalg.inv(cov)
                diff = points - mu
                dists = np.sqrt(np.einsum("ij,jk,ik->i", diff, inv_cov, diff))

                max_dist = np.max(dists)
                phi_vals = (
                    dists / (max_dist + 1e-8)
                    if max_dist > 0
                    else np.zeros_like(dists, dtype=np.float32)
                )

                phi_map[region_mask] = phi_vals.astype(np.float32)

        return phi_map

    def forward(self, predict, target, weight=None):
        assert predict.dim() == 4 and target.dim() == 3
        losses = []

        for i in range(predict.size(0)):
            t = target[i]
            p = predict[i]

            mask = (t >= 0) & (t != self.ignore_label)
            if mask.sum() == 0:
                continue

            t_valid = t[mask]
            p_valid = p.permute(1, 2, 0)[mask]

            ce = F.cross_entropy(p_valid, t_valid, weight=weight, reduction="none")

            phi = self.compute_phi(t.detach().cpu().numpy())
            phi_tensor = torch.from_numpy(phi).to(t.device)
            phi_valid = phi_tensor[mask]

            weighted_loss = ce * (1.0 + self.gamma * phi_valid)

            loss = weighted_loss.mean() if self.size_average else weighted_loss.sum()
            losses.append(loss)

        if len(losses) == 0:
            return torch.tensor(0.0, requires_grad=True, device=predict.device)

        return sum(losses) / len(losses)


def loss_calc(pred, label, weights):
    """
    This function returns overall loss for semantic segmentation
    """
    # out shape batch_size x channels x h x w -> batch_size x channels x h x w
    # label shape h x w x 1 x batch_size  -> batch_size x 1 x h x w
    label = Variable(label.long()).cuda()
    criterion = MahalanobisDistanceBoundaryLoss().cuda()
    criteriona = AngleLoss(classes=[1, 2]).cuda()

    return criterion(pred, label, weights) + 0.5 * criteriona(pred, label)


def CrossEntropy2d(input, target, weight=None, size_average=True):
    """2D version of the cross entropy loss"""
    dim = input.dim()
    if dim == 2:
        return F.cross_entropy(input, target, weight, size_average)
    elif dim == 4:
        output = input.view(input.size(0), input.size(1), -1)
        output = torch.transpose(output, 1, 2).contiguous()
        output = output.view(-1, output.size(2))
        target = target.view(-1)
        return F.cross_entropy(output, target, weight, size_average)
    else:
        raise ValueError("Expected 2 or 4 dimensions (got {})".format(dim))


def accuracy(input, target):
    return 100 * float(np.count_nonzero(input == target)) / target.size


def metrics(predictions, gts, label_values=LABELS):
    cm = confusion_matrix(gts, predictions, labels=range(len(label_values)))

    print("Confusion matrix :")
    print(cm)
    # Compute global accuracy
    total = sum(sum(cm))
    accuracy = sum([cm[x][x] for x in range(len(cm))])
    accuracy *= 100 / float(total)
    print("%d pixels processed" % (total))
    print("Total accuracy : %.2f" % (accuracy))

    Acc = np.diag(cm) / cm.sum(axis=1)
    for l_id, score in enumerate(Acc):
        print("%s: %.4f" % (label_values[l_id], score))
    print("---")

    # Compute F1 score
    F1Score = np.zeros(len(label_values))
    for i in range(len(label_values)):
        try:
            F1Score[i] = 2.0 * cm[i, i] / (np.sum(cm[i, :]) + np.sum(cm[:, i]))
        except:
            # Ignore exception if there is no element in class i for test set
            pass
    print("F1Score :")
    for l_id, score in enumerate(F1Score):
        print("%s: %.4f" % (label_values[l_id], score))
    print("mean F1Score: %.4f" % (np.nanmean(F1Score[:])))
    print("---")

    # Compute kappa coefficient
    total = np.sum(cm)
    pa = np.trace(cm) / float(total)
    pe = np.sum(np.sum(cm, axis=0) * np.sum(cm, axis=1)) / float(total * total)
    kappa = (pa - pe) / (1 - pe)
    print("Kappa: %.4f" % (kappa))

    # Compute MIoU coefficient
    MIoU = np.diag(cm) / (np.sum(cm, axis=1) + np.sum(cm, axis=0) - np.diag(cm))
    print(MIoU)
    MIoU = np.nanmean(MIoU[:])
    print("mean MIoU: %.4f" % (MIoU))
    print("---")

    return MIoU
