# Copyright The PyTorch Lightning team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections.abc import Sequence
from typing import Any, Callable, ClassVar, List, Optional, Tuple, Union

import torch
from torch import Tensor
from torch import distributed as dist
from typing_extensions import Literal

from torchmetrics.detection.helpers import (
    CocoBackend,
    _calculate_map_with_coco,
    _get_safe_item_values,
    _input_validator,
    _validate_iou_type_arg,
)
from torchmetrics.metric import Metric
from torchmetrics.utilities.imports import (
    _FASTER_COCO_EVAL_AVAILABLE,
    _MATPLOTLIB_AVAILABLE,
    _PYCOCOTOOLS_AVAILABLE,
    _TORCHVISION_AVAILABLE,
)
from torchmetrics.utilities.plot import _AX_TYPE, _PLOT_OUT_TYPE

if not _MATPLOTLIB_AVAILABLE:
    __doctest_skip__ = ["MeanAveragePrecision.plot"]

if not (_PYCOCOTOOLS_AVAILABLE or _FASTER_COCO_EVAL_AVAILABLE):
    __doctest_skip__ = [
        "MeanAveragePrecision.plot",
        "MeanAveragePrecision",
        "MeanAveragePrecision.tm_to_coco",
        "MeanAveragePrecision.coco_to_tm",
    ]


class MeanAveragePrecision(Metric):
    r"""Compute the `Mean-Average-Precision (mAP) and Mean-Average-Recall (mAR)`_ for object detection predictions.

    .. math::
        \text{mAP} = \frac{1}{n} \sum_{i=1}^{n} AP_i

    where :math:`AP_i` is the average precision for class :math:`i` and :math:`n` is the number of classes. The average
    precision is defined as the area under the precision-recall curve. For object detection the recall and precision are
    defined based on the intersection of union (IoU) between the predicted bounding boxes and the ground truth bounding
    boxes e.g. if two boxes have an IoU > t (with t being some threshold) they are considered a match and therefore
    considered a true positive. The precision is then defined as the number of true positives divided by the number of
    all detected boxes and the recall is defined as the number of true positives divided by the number of all ground
    boxes.

    As input to ``forward`` and ``update`` the metric accepts the following input:

    - ``preds`` (:class:`~List`): A list consisting of dictionaries each containing the key-values
      (each dictionary corresponds to a single image). Parameters that should be provided per dict

        - ``boxes`` (:class:`~torch.Tensor`): float tensor of shape ``(num_boxes, 4)`` containing ``num_boxes``
          detection boxes of the format specified in the constructor.
          By default, this method expects ``(xmin, ymin, xmax, ymax)`` in absolute image coordinates, but can be changed
          using the ``box_format`` parameter. Only required when `iou_type="bbox"`.
        - ``scores`` (:class:`~torch.Tensor`): float tensor of shape ``(num_boxes)`` containing detection scores for the
          boxes.
        - ``labels`` (:class:`~torch.Tensor`): integer tensor of shape ``(num_boxes)`` containing 0-indexed detection
          classes for the boxes.
        - ``masks`` (:class:`~torch.Tensor`): boolean tensor of shape ``(num_boxes, image_height, image_width)``
          containing boolean masks. Only required when `iou_type="segm"`.

    - ``target`` (:class:`~List`): A list consisting of dictionaries each containing the key-values
      (each dictionary corresponds to a single image). Parameters that should be provided per dict:

        - ``boxes`` (:class:`~torch.Tensor`): float tensor of shape ``(num_boxes, 4)`` containing ``num_boxes`` ground
          truth boxes of the format specified in the constructor. only required when `iou_type="bbox"`.
          By default, this method expects ``(xmin, ymin, xmax, ymax)`` in absolute image coordinates.
        - ``labels`` (:class:`~torch.Tensor`): integer tensor of shape ``(num_boxes)`` containing 0-indexed ground truth
          classes for the boxes.
        - ``masks`` (:class:`~torch.Tensor`): boolean tensor of shape ``(num_boxes, image_height, image_width)``
          containing boolean masks. Only required when `iou_type="segm"`.
        - ``iscrowd`` (:class:`~torch.Tensor`): integer tensor of shape ``(num_boxes)`` containing 0/1 values indicating
          whether the bounding box/masks indicate a crowd of objects. Value is optional, and if not provided it will
          automatically be set to 0.
        - ``area`` (:class:`~torch.Tensor`): float tensor of shape ``(num_boxes)`` containing the area of the object.
          Value is optional, and if not provided will be automatically calculated based on the bounding box/masks
          provided. Only affects which samples contribute to the `map_small`, `map_medium`, `map_large` values

    As output of ``forward`` and ``compute`` the metric returns the following output:

    - ``map_dict``: A dictionary containing the following key-values:

        - map: (:class:`~torch.Tensor`), global mean average precision which by default is defined as mAP50-95 e.g. the
          mean average precision for IoU thresholds 0.50, 0.55, 0.60, ..., 0.95 averaged over all classes and areas. If
          the IoU thresholds are changed this value will be calculated with the new thresholds.
        - map_small: (:class:`~torch.Tensor`), mean average precision for small objects (area < 32^2 pixels)
        - map_medium:(:class:`~torch.Tensor`), mean average precision for medium objects (32^2  pixels < area < 96^2
          pixels)
        - map_large: (:class:`~torch.Tensor`), mean average precision for large objects (area > 96^2 pixels)
        - mar_{mdt[0]}: (:class:`~torch.Tensor`), mean average recall for `max_detection_thresholds[0]` (default 1)
          detection per image
        - mar_{mdt[1]}: (:class:`~torch.Tensor`), mean average recall for `max_detection_thresholds[1]` (default 10)
          detection per image
        - mar_{mdt[1]}: (:class:`~torch.Tensor`), mean average recall for `max_detection_thresholds[2]` (default 100)
          detection per image
        - mar_small: (:class:`~torch.Tensor`), mean average recall for small objects (area < 32^2  pixels)
        - mar_medium: (:class:`~torch.Tensor`), mean average recall for medium objects (32^2 pixels < area < 96^2
          pixels)
        - mar_large: (:class:`~torch.Tensor`), mean average recall for large objects (area > 96^2  pixels)
        - map_50: (:class:`~torch.Tensor`) (-1 if 0.5 not in the list of iou thresholds), mean average precision at
          IoU=0.50
        - map_75: (:class:`~torch.Tensor`) (-1 if 0.75 not in the list of iou thresholds), mean average precision at
          IoU=0.75
        - map_per_class: (:class:`~torch.Tensor`) (-1 if class metrics are disabled), mean average precision per
          observed class
        - mar_{mdt[2]}_per_class: (:class:`~torch.Tensor`) (-1 if class metrics are disabled), mean average recall for
          `max_detection_thresholds[2]` (default 100) detections per image per observed class
        - classes (:class:`~torch.Tensor`), list of all observed classes

    For an example on how to use this metric check the `torchmetrics mAP example`_.

    .. attention::
        The ``map`` score is calculated with @[ IoU=self.iou_thresholds | area=all | max_dets=max_detection_thresholds ]
        e.g. the mean average precision for IoU thresholds 0.50, 0.55, 0.60, ..., 0.95 averaged over all classes and
        all areas and all max detections per image. If the IoU thresholds are changed this value will be calculated with
        the new thresholds.
        **Caution:** If the initialization parameters are changed, dictionary keys for mAR can change as well.

    .. important::
        This metric supports, at the moment, two different backends for the evaluation. The default backend is
        ``"pycocotools"``, which either require the official `pycocotools`_ implementation or this
        `fork of pycocotools`_ to be installed. We recommend using the fork as it is better maintained and easily
        available to install via pip: `pip install pycocotools`. It is also this fork that will be installed if you
        install ``torchmetrics[detection]``. The second backend is the `faster-coco-eval`_ implementation, which can be
        installed with ``pip install faster-coco-eval``. This implementation is a maintained open-source implementation
        that is faster and corrects certain corner cases that the official implementation has. Our own testing has shown
        that the results are identical to the official implementation. Regardless of the backend we also require you to
        have `torchvision` version 0.8.0 or newer installed. Please install with ``pip install torchvision>=0.8`` or
        ``pip install torchmetrics[detection]``.

    Args:
        box_format:
            Input format of given boxes. Supported formats are:

                - 'xyxy': boxes are represented via corners, x1, y1 being top left and x2, y2 being bottom right.
                - 'xywh' : boxes are represented via corner, width and height, x1, y2 being top left, w, h being
                  width and height. This is the default format used by pycoco and all input formats will be converted
                  to this.
                - 'cxcywh': boxes are represented via centre, width and height, cx, cy being center of box, w, h being
                  width and height.

        iou_type:
            Type of input (either masks or bounding-boxes) used for computing IOU. Supported IOU types are
            ``"bbox"`` or ``"segm"`` or both as a tuple.
        iou_thresholds:
            IoU thresholds for evaluation. If set to ``None`` it corresponds to the stepped range ``[0.5,...,0.95]``
            with step ``0.05``. Else provide a list of floats.
        rec_thresholds:
            Recall thresholds for evaluation. If set to ``None`` it corresponds to the stepped range ``[0,...,1]``
            with step ``0.01``. Else provide a list of floats.
        max_detection_thresholds:
            Thresholds on max detections per image. If set to `None` will use thresholds ``[1, 10, 100]``.
            Else, please provide a list of ints of length 3, which is the only supported length by both backends.
        class_metrics:
            Option to enable per-class metrics for mAP and mAR_100. Has a performance impact that scales linearly with
            the number of classes in the dataset.
        extended_summary:
            Option to enable extended summary with additional metrics including IOU, precision and recall. The output
            dictionary will contain the following extra key-values:

                - ``ious``: a dictionary containing the IoU values for every image/class combination e.g.
                  ``ious[(0,0)]`` would contain the IoU for image 0 and class 0. Each value is a tensor with shape
                  ``(n,m)`` where ``n`` is the number of detections and ``m`` is the number of ground truth boxes for
                  that image/class combination.
                - ``precision``: a tensor of shape ``(TxRxKxAxM)`` containing the precision values. Here ``T`` is the
                  number of IoU thresholds, ``R`` is the number of recall thresholds, ``K`` is the number of classes,
                  ``A`` is the number of areas and ``M`` is the number of max detections per image.
                - ``recall``: a tensor of shape ``(TxKxAxM)`` containing the recall values. Here ``T`` is the number of
                  IoU thresholds, ``K`` is the number of classes, ``A`` is the number of areas and ``M`` is the number
                  of max detections per image.
                - ``scores``: a tensor of shape ``(TxRxKxAxM)`` containing the confidence scores.  Here ``T`` is the
                  number of IoU thresholds, ``R`` is the number of recall thresholds, ``K`` is the number of classes,
                  ``A`` is the number of areas and ``M`` is the number of max detections per image.

        average:
            Method for averaging scores over labels. Choose between "``"macro"`` and ``"micro"``.
        backend:
            Backend to use for the evaluation. Choose between ``"pycocotools"`` and ``"faster_coco_eval"``.

        kwargs: Additional keyword arguments, see :ref:`Metric kwargs` for more info.

    Raises:
        ModuleNotFoundError:
            If ``pycocotools`` is not installed
        ModuleNotFoundError:
            If ``torchvision`` is not installed or version installed is lower than 0.8.0
        ValueError:
            If ``box_format`` is not one of ``"xyxy"``, ``"xywh"`` or ``"cxcywh"``
        ValueError:
            If ``iou_type`` is not one of ``"bbox"`` or ``"segm"``
        ValueError:
            If ``iou_thresholds`` is not None or a list of floats
        ValueError:
            If ``rec_thresholds`` is not None or a list of floats
        ValueError:
            If ``max_detection_thresholds`` is not None or a list of ints
        ValueError:
            If ``class_metrics`` is not a boolean

    Example::

        Basic example for when `iou_type="bbox"`. In this case the ``boxes`` key is required in the input dictionaries,
        in addition to the ``scores`` and ``labels`` keys.

        >>> from torch import tensor
        >>> from torchmetrics.detection import MeanAveragePrecision
        >>> preds = [
        ...   dict(
        ...     boxes=tensor([[258.0, 41.0, 606.0, 285.0]]),
        ...     scores=tensor([0.536]),
        ...     labels=tensor([0]),
        ...   )
        ... ]
        >>> target = [
        ...   dict(
        ...     boxes=tensor([[214.0, 41.0, 562.0, 285.0]]),
        ...     labels=tensor([0]),
        ...   )
        ... ]
        >>> metric = MeanAveragePrecision(iou_type="bbox")
        >>> metric.update(preds, target)
        >>> from pprint import pprint
        >>> pprint(metric.compute())
        {'classes': tensor(0, dtype=torch.int32),
         'map': tensor(0.6000),
         'map_50': tensor(1.),
         'map_75': tensor(1.),
         'map_large': tensor(0.6000),
         'map_medium': tensor(-1.),
         'map_per_class': tensor(-1.),
         'map_small': tensor(-1.),
         'mar_1': tensor(0.6000),
         'mar_10': tensor(0.6000),
         'mar_100': tensor(0.6000),
         'mar_100_per_class': tensor(-1.),
         'mar_large': tensor(0.6000),
         'mar_medium': tensor(-1.),
         'mar_small': tensor(-1.)}

    Example::

        Basic example for when `iou_type="segm"`. In this case the ``masks`` key is required in the input dictionaries,
        in addition to the ``scores`` and ``labels`` keys.

        >>> from torch import tensor
        >>> from torchmetrics.detection import MeanAveragePrecision
        >>> mask_pred = [
        ...   [0, 0, 0, 0, 0],
        ...   [0, 0, 1, 1, 0],
        ...   [0, 0, 1, 1, 0],
        ...   [0, 0, 0, 0, 0],
        ...   [0, 0, 0, 0, 0],
        ... ]
        >>> mask_tgt = [
        ...   [0, 0, 0, 0, 0],
        ...   [0, 0, 1, 0, 0],
        ...   [0, 0, 1, 1, 0],
        ...   [0, 0, 1, 0, 0],
        ...   [0, 0, 0, 0, 0],
        ... ]
        >>> preds = [
        ...   dict(
        ...     masks=tensor([mask_pred], dtype=torch.bool),
        ...     scores=tensor([0.536]),
        ...     labels=tensor([0]),
        ...   )
        ... ]
        >>> target = [
        ...   dict(
        ...     masks=tensor([mask_tgt], dtype=torch.bool),
        ...     labels=tensor([0]),
        ...   )
        ... ]
        >>> metric = MeanAveragePrecision(iou_type="segm")
        >>> metric.update(preds, target)
        >>> from pprint import pprint
        >>> pprint(metric.compute())
        {'classes': tensor(0, dtype=torch.int32),
         'map': tensor(0.2000),
         'map_50': tensor(1.),
         'map_75': tensor(0.),
         'map_large': tensor(-1.),
         'map_medium': tensor(-1.),
         'map_per_class': tensor(-1.),
         'map_small': tensor(0.2000),
         'mar_1': tensor(0.2000),
         'mar_10': tensor(0.2000),
         'mar_100': tensor(0.2000),
         'mar_100_per_class': tensor(-1.),
         'mar_large': tensor(-1.),
         'mar_medium': tensor(-1.),
         'mar_small': tensor(0.2000)}

    """

    is_differentiable: bool = False
    higher_is_better: Optional[bool] = True
    full_state_update: bool = True
    plot_lower_bound: float = 0.0
    plot_upper_bound: float = 1.0

    # --- DDP Sync Strategy ---
    # States use "indexed tensors" with image ID in column 0 for efficient distributed sync.
    # This enables O(1) all_gather ops instead of O(N) per-image gathers, and supports unequal
    # image counts per rank (common with drop_last=False). During _sync_dist, img_idx is offset
    # by cumulative image counts from prior ranks.
    #
    # Boxes/labels/scores: [N, 2+] tensors where col 0 = img_idx.
    # Masks (RLE): Two tensors - mask_rle (flat uint8 bytes) + mask_meta (offsets/lengths).
    #   During sync, img_idx is offset by prior ranks' image counts, and start_offset by
    #   prior ranks' RLE byte counts, so slicing works correctly after concatenation.

    # Indexed tensor states: col 0 is image index, remaining cols are data
    detection_box: Tensor  # [N, 5]: img_idx, x, y, w, h (xywh format after box_convert)
    detection_scores: Tensor  # [N, 2]: img_idx, score
    detection_labels: Tensor  # [N, 2]: img_idx, label
    groundtruth_box: Tensor  # [N, 5]: img_idx, x, y, w, h
    groundtruth_labels: Tensor  # [N, 2]: img_idx, label
    groundtruth_crowds: Tensor  # [N, 2]: img_idx, iscrowd
    groundtruth_area: Tensor  # [N, 2]: img_idx, area
    _num_images: Tensor  # image count for distributed index offset

    # Indexed tensor states for masks (RLE-encoded)
    # mask_rle: 1D tensor of all RLE bytes concatenated (dtype=uint8)
    # mask_meta: [N, 6] where cols are (img_idx, mask_idx_within_img, size_h, size_w, start_offset, length)
    detection_mask_rle: Tensor
    detection_mask_meta: Tensor
    groundtruth_mask_rle: Tensor
    groundtruth_mask_meta: Tensor

    # Internal list accumulators for O(1) update() calls (not metric states)
    _detection_box_list: List[Tensor]
    _detection_scores_list: List[Tensor]
    _detection_labels_list: List[Tensor]
    _groundtruth_box_list: List[Tensor]
    _groundtruth_labels_list: List[Tensor]
    _groundtruth_crowds_list: List[Tensor]
    _groundtruth_area_list: List[Tensor]
    _detection_mask_rle_list: List[Tensor]
    _detection_mask_meta_list: List[Tensor]
    _groundtruth_mask_rle_list: List[Tensor]
    _groundtruth_mask_meta_list: List[Tensor]

    warn_on_many_detections: bool = True

    __jit_unused_properties__: ClassVar[List[str]] = [
        "is_differentiable",
        "higher_is_better",
        "plot_lower_bound",
        "plot_upper_bound",
        "plot_legend_name",
        "metric_state",
        "_update_called",
        # below is added for specifically for this metric
        "_coco_backend",
    ]

    def __init__(
        self,
        box_format: Literal["xyxy", "xywh", "cxcywh"] = "xyxy",
        iou_type: Union[Literal["bbox", "segm"], Tuple[Literal["bbox", "segm"], ...]] = "bbox",
        iou_thresholds: Optional[List[float]] = None,
        rec_thresholds: Optional[List[float]] = None,
        max_detection_thresholds: Optional[List[int]] = None,
        class_metrics: bool = False,
        extended_summary: bool = False,
        average: Literal["macro", "micro"] = "macro",
        backend: Literal["pycocotools", "faster_coco_eval"] = "pycocotools",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        if not (_PYCOCOTOOLS_AVAILABLE or _FASTER_COCO_EVAL_AVAILABLE):
            raise ModuleNotFoundError(
                "`MAP` metric requires that `pycocotools` or `faster-coco-eval` installed."
                " Please install with `pip install pycocotools` or `pip install faster-coco-eval` or"
                " `pip install torchmetrics[detection]`."
            )
        if not _TORCHVISION_AVAILABLE:
            raise ModuleNotFoundError(
                f"Metric `{iou_type}` requires that `torchvision` is installed."
                " Please install with `pip install torchmetrics[detection]`."
            )

        allowed_box_formats = ("xyxy", "xywh", "cxcywh")
        if box_format not in allowed_box_formats:
            raise ValueError(f"Expected argument `box_format` to be one of {allowed_box_formats} but got {box_format}")
        self.box_format = box_format

        self.iou_type = _validate_iou_type_arg(iou_type)

        if iou_thresholds is not None and not isinstance(iou_thresholds, list):
            raise ValueError(
                f"Expected argument `iou_thresholds` to either be `None` or a list of floats but got {iou_thresholds}"
            )
        self.iou_thresholds = iou_thresholds or torch.linspace(0.5, 0.95, round((0.95 - 0.5) / 0.05) + 1).tolist()

        if rec_thresholds is not None and not isinstance(rec_thresholds, list):
            raise ValueError(
                f"Expected argument `rec_thresholds` to either be `None` or a list of floats but got {rec_thresholds}"
            )
        self.rec_thresholds = rec_thresholds or torch.linspace(0.0, 1.00, round(1.00 / 0.01) + 1).tolist()

        if max_detection_thresholds is not None and not isinstance(max_detection_thresholds, list):
            raise ValueError(
                f"Expected argument `max_detection_thresholds` to either be `None` or a list of ints"
                f" but got {max_detection_thresholds}"
            )
        if max_detection_thresholds is not None and len(max_detection_thresholds) != 3:
            raise ValueError(
                "When providing a list of max detection thresholds it should have length 3."
                f" Got value {len(max_detection_thresholds)}"
            )
        max_det_threshold, _ = torch.sort(torch.tensor(max_detection_thresholds or [1, 10, 100], dtype=torch.int))
        self.max_detection_thresholds = max_det_threshold.tolist()

        if not isinstance(class_metrics, bool):
            raise ValueError("Expected argument `class_metrics` to be a boolean")
        self.class_metrics = class_metrics

        if not isinstance(extended_summary, bool):
            raise ValueError("Expected argument `extended_summary` to be a boolean")
        self.extended_summary = extended_summary

        if average not in ("macro", "micro"):
            raise ValueError(f"Expected argument `average` to be one of ('macro', 'micro') but got {average}")
        self.average = average

        self._coco_backend = CocoBackend(backend)

        # Indexed tensor states: col 0 = image index, enables efficient dist sync via cat
        self.add_state("detection_box", default=torch.empty(0, 5), dist_reduce_fx="cat")
        self.add_state("detection_scores", default=torch.empty(0, 2), dist_reduce_fx="cat")
        self.add_state("detection_labels", default=torch.empty(0, 2), dist_reduce_fx="cat")
        self.add_state("groundtruth_box", default=torch.empty(0, 5), dist_reduce_fx="cat")
        self.add_state("groundtruth_labels", default=torch.empty(0, 2), dist_reduce_fx="cat")
        self.add_state("groundtruth_crowds", default=torch.empty(0, 2), dist_reduce_fx="cat")
        self.add_state("groundtruth_area", default=torch.empty(0, 2), dist_reduce_fx="cat")
        self.add_state("_num_images", default=torch.tensor(0, dtype=torch.long), dist_reduce_fx="sum")

        # Indexed tensor states for masks (RLE-encoded)
        # mask_rle: 1D tensor of all RLE bytes concatenated (dtype=uint8), dist_reduce_fx="cat"
        # mask_meta: [N, 6] where cols are (img_idx, mask_idx, size_h, size_w, start_offset, length)
        self.add_state("detection_mask_rle", default=torch.empty(0, dtype=torch.uint8), dist_reduce_fx="cat")
        self.add_state("detection_mask_meta", default=torch.empty(0, 6, dtype=torch.long), dist_reduce_fx="cat")
        self.add_state("groundtruth_mask_rle", default=torch.empty(0, dtype=torch.uint8), dist_reduce_fx="cat")
        self.add_state("groundtruth_mask_meta", default=torch.empty(0, 6, dtype=torch.long), dist_reduce_fx="cat")

        # Internal list accumulators for O(1) update() calls. These are concatenated into
        # the tensor states once in _finalize_lists() before compute/sync.
        self._init_list_accumulators()

    def _init_list_accumulators(self) -> None:
        """Initialize internal list accumulators for efficient update() calls."""
        self._detection_box_list: List[Tensor] = []
        self._detection_scores_list: List[Tensor] = []
        self._detection_labels_list: List[Tensor] = []
        self._groundtruth_box_list: List[Tensor] = []
        self._groundtruth_labels_list: List[Tensor] = []
        self._groundtruth_crowds_list: List[Tensor] = []
        self._groundtruth_area_list: List[Tensor] = []
        self._detection_mask_rle_list: List[Tensor] = []
        self._detection_mask_meta_list: List[Tensor] = []
        self._groundtruth_mask_rle_list: List[Tensor] = []
        self._groundtruth_mask_meta_list: List[Tensor] = []

    def _finalize_lists(self) -> None:
        """Concatenate list accumulators into tensor states.

        This is called once before compute() or _sync_dist() to convert the O(1) list
        appends into the final tensor format. This avoids O(N²) memory from repeated
        torch.cat() calls in update().
        """
        # Map state attributes to their corresponding list accumulators
        state_list_pairs = [
            ("detection_box", "_detection_box_list"),
            ("detection_scores", "_detection_scores_list"),
            ("detection_labels", "_detection_labels_list"),
            ("groundtruth_box", "_groundtruth_box_list"),
            ("groundtruth_labels", "_groundtruth_labels_list"),
            ("groundtruth_crowds", "_groundtruth_crowds_list"),
            ("groundtruth_area", "_groundtruth_area_list"),
            ("detection_mask_rle", "_detection_mask_rle_list"),
            ("detection_mask_meta", "_detection_mask_meta_list"),
            ("groundtruth_mask_rle", "_groundtruth_mask_rle_list"),
            ("groundtruth_mask_meta", "_groundtruth_mask_meta_list"),
        ]

        for state_attr, list_attr in state_list_pairs:
            pending = getattr(self, list_attr)
            if pending:
                current = getattr(self, state_attr)
                setattr(self, state_attr, torch.cat([current.to(pending[0].device)] + pending, dim=0))
                setattr(self, list_attr, [])

    def _indexed_tensor_to_list(self, indexed_tensor: Tensor, num_images: int) -> List[Tensor]:
        """Convert an indexed tensor back to a list of tensors per image.

        Uses argsort-based grouping for O(N log N) complexity instead of O(N * num_images)
        from iterating with boolean masks.

        Args:
            indexed_tensor: Tensor with shape [N, D] where first column is image index
            num_images: Total number of images

        Returns:
            List of tensors, one per image, containing the data columns (without image index).

        """
        if indexed_tensor.numel() == 0:
            # Handle empty tensor case - preserve correct shape for downstream code
            # indexed_tensor has shape [0, D], so data columns would be [0, D-1]
            num_data_cols = indexed_tensor.shape[1] - 1 if indexed_tensor.dim() == 2 else 0
            if num_data_cols == 1:
                # Single data column -> return 1D empty tensors
                return [torch.empty(0, dtype=indexed_tensor.dtype, device=indexed_tensor.device)
                        for _ in range(num_images)]
            # Multiple data columns -> return 2D empty tensors with correct shape
            return [torch.empty(0, num_data_cols, dtype=indexed_tensor.dtype, device=indexed_tensor.device)
                    for _ in range(num_images)]

        img_indices = indexed_tensor[:, 0].long()
        data = indexed_tensor[:, 1:]
        if data.shape[1] == 1:
            data = data.squeeze(1)

        # Sort by image index for efficient grouping
        sort_order = torch.argsort(img_indices)
        sorted_indices = img_indices[sort_order]
        sorted_data = data[sort_order] if data.dim() == 1 else data[sort_order, :]

        # Count elements per image using bincount (O(N))
        counts = torch.bincount(sorted_indices, minlength=num_images)

        # Split sorted data by counts
        result: List[Tensor] = []
        start = 0
        for count in counts.tolist():
            end = start + count
            if data.dim() == 1:
                result.append(sorted_data[start:end])
            else:
                result.append(sorted_data[start:end])
            start = end

        return result

    def _masks_to_indexed_tensors(
        self, masks: Optional[tuple], img_idx: int, current_rle_length: int
    ) -> Tuple[Tensor, Tensor]:
        """Convert RLE mask tuples to indexed tensors for efficient distributed sync.

        Args:
            masks: Tuple of (size, counts) pairs where size is (h, w) and counts is RLE bytes,
                or None/empty tuple if no masks.
            img_idx: Image index for this set of masks.
            current_rle_length: Current length of the RLE tensor being appended to.

        Returns:
            Tuple of (rle_tensor, meta_tensor) where:
                - rle_tensor: 1D uint8 tensor of concatenated RLE bytes
                - meta_tensor: [N, 6] long tensor with cols (img_idx, mask_idx, size_h, size_w, start_offset, length)

        """
        if not masks:
            return torch.empty(0, dtype=torch.uint8), torch.empty(0, 6, dtype=torch.long)

        all_bytes = []
        meta_rows = []
        current_offset = current_rle_length

        for mask_idx, (size, counts) in enumerate(masks):
            # counts is bytes object from pycocotools RLE encoding.
            # pycocotools uses latin-1 (ISO-8859-1) encoding for RLE 'counts' field because it's
            # a binary-safe single-byte encoding that preserves all byte values 0-255.
            # When counts comes from JSON (string), we encode it back to bytes using latin-1.
            rle_bytes = list(counts) if isinstance(counts, bytes) else list(counts.encode("latin-1"))
            length = len(rle_bytes)

            all_bytes.extend(rle_bytes)
            meta_rows.append([img_idx, mask_idx, size[0], size[1], current_offset, length])
            current_offset += length

        rle_tensor = torch.tensor(all_bytes, dtype=torch.uint8)
        meta_tensor = torch.tensor(meta_rows, dtype=torch.long)

        return rle_tensor, meta_tensor

    def _reconstruct_masks_from_tensors(self, rle_tensor: Tensor, meta_tensor: Tensor, num_images: int) -> List[tuple]:
        """Reconstruct mask tuples from indexed tensors.

        Args:
            rle_tensor: 1D uint8 tensor of concatenated RLE bytes.
            meta_tensor: [N, 6] tensor with cols (img_idx, mask_idx, size_h, size_w, start_offset, length).
            num_images: Total number of images.

        Returns:
            List of tuples, one per image. Each tuple contains (size, counts) pairs for that image's masks.

        """
        if meta_tensor.numel() == 0:
            return [() for _ in range(num_images)]

        result: List[tuple] = []
        rle_bytes = rle_tensor.cpu().numpy().tobytes()
        meta = meta_tensor.cpu().numpy()

        for img_idx in range(num_images):
            img_mask = meta[:, 0] == img_idx
            img_meta = meta[img_mask]

            if len(img_meta) == 0:
                result.append(())
                continue

            # Sort by mask_idx within image to maintain order
            sort_order = img_meta[:, 1].argsort()
            img_meta = img_meta[sort_order]

            masks = []
            for row in img_meta:
                _, _, size_h, size_w, start_offset, length = row
                # Bounds check to prevent corruption from invalid offsets
                if start_offset < 0 or start_offset + length > len(rle_bytes):
                    raise ValueError(
                        f"Invalid RLE slice: offset={start_offset}, length={length}, total={len(rle_bytes)}"
                    )
                mask_bytes = rle_bytes[start_offset : start_offset + length]
                masks.append(((int(size_h), int(size_w)), mask_bytes))

            result.append(tuple(masks))

        return result

    def tm_to_coco(self, name: str = "tm_map_input") -> None:
        """Utility function for converting the input for this metric to coco format and saving it to a json file.

        This function should be used after calling `.update(...)` or `.forward(...)` on all data that should be written
        to the file, as the input is then internally cached. The function then converts to information to coco format
        a writes it to json files.

        Args:
            name: Name of the output file, which will be appended with "_preds.json" and "_target.json"

        Example:
            >>> from torch import tensor
            >>> from torchmetrics.detection import MeanAveragePrecision
            >>> preds = [
            ...   dict(
            ...     boxes=tensor([[258.0, 41.0, 606.0, 285.0]]),
            ...     scores=tensor([0.536]),
            ...     labels=tensor([0]),
            ...   )
            ... ]
            >>> target = [
            ...   dict(
            ...     boxes=tensor([[214.0, 41.0, 562.0, 285.0]]),
            ...     labels=tensor([0]),
            ...   )
            ... ]
            >>> metric = MeanAveragePrecision(iou_type="bbox")
            >>> metric.update(preds, target)
            >>> metric.tm_to_coco("tm_map_input")

        """
        num_images = int(self._num_images.item())

        # Convert indexed tensors back to lists for COCO backend
        groundtruth_labels_list = [t.long() for t in self._indexed_tensor_to_list(self.groundtruth_labels, num_images)]
        groundtruth_box_list = (
            self._indexed_tensor_to_list(self.groundtruth_box, num_images) if "bbox" in self.iou_type else []
        )
        groundtruth_crowds_list = self._indexed_tensor_to_list(self.groundtruth_crowds, num_images)
        groundtruth_area_list = self._indexed_tensor_to_list(self.groundtruth_area, num_images)
        detection_labels_list = [t.long() for t in self._indexed_tensor_to_list(self.detection_labels, num_images)]
        detection_box_list = (
            self._indexed_tensor_to_list(self.detection_box, num_images) if "bbox" in self.iou_type else []
        )
        detection_scores_list = self._indexed_tensor_to_list(self.detection_scores, num_images)

        # Convert masks from indexed tensors back to lists for COCO backend
        groundtruth_mask_list = (
            self._reconstruct_masks_from_tensors(self.groundtruth_mask_rle, self.groundtruth_mask_meta, num_images)
            if "segm" in self.iou_type
            else []
        )
        detection_mask_list = (
            self._reconstruct_masks_from_tensors(self.detection_mask_rle, self.detection_mask_meta, num_images)
            if "segm" in self.iou_type
            else []
        )

        self._coco_backend.tm_to_coco(
            groundtruth_labels_list,
            groundtruth_box_list,
            groundtruth_mask_list,
            groundtruth_crowds_list,
            groundtruth_area_list,
            detection_labels_list,
            detection_box_list,
            detection_mask_list,
            detection_scores_list,
            name,
            self.iou_type,
        )

    def coco_to_tm(
        self,
        coco_preds: str,
        coco_target: str,
        iou_type: Union[Literal["bbox", "segm"], Tuple[Literal["bbox", "segm"], ...]] = ("bbox",),
        backend: Literal["pycocotools", "faster_coco_eval"] = "pycocotools",
    ) -> Tuple[List[dict[str, Tensor]], List[dict[str, Tensor]]]:
        """Utility function for converting .json coco format files to the input format of this metric.

        The function accepts a file for the predictions and a file for the target in coco format and converts them to
        a list of dictionaries containing the boxes, labels and scores in the input format of this metric.

        Args:
            coco_preds: Path to the json file containing the predictions in coco format
            coco_target: Path to the json file containing the targets in coco format
            iou_type: Type of input, either `bbox` for bounding boxes or `segm` for segmentation masks
            backend: Backend to use for the conversion. Either `pycocotools` or `faster_coco_eval`.

        Returns:
            A tuple containing the predictions and targets in the input format of this metric. Each element of the
            tuple is a list of dictionaries containing the boxes, labels and scores.

        Example:
            >>> # File formats are defined at https://cocodataset.org/#format-data
            >>> # Example files can be found at
            >>> # https://github.com/cocodataset/cocoapi/tree/master/results
            >>> from torchmetrics.detection import MeanAveragePrecision
            >>> preds, target = MeanAveragePrecision().coco_to_tm(
            ...   "instances_val2014_fakebbox100_results.json",
            ...   "val2014_fake_eval_res.txt.json"
            ...   iou_type="bbox"
            ... )  # doctest: +SKIP

        """
        return self._coco_backend.coco_to_tm(coco_preds, coco_target, iou_type, backend)

    def update(self, preds: list[dict[str, Tensor]], target: list[dict[str, Tensor]]) -> None:
        """Update metric state.

        Raises:
            ValueError:
                If ``preds`` is not of type (:class:`~List[Dict[str, Tensor]]`)
            ValueError:
                If ``target`` is not of type ``List[Dict[str, Tensor]]``
            ValueError:
                If ``preds`` and ``target`` are not of the same length
            ValueError:
                If any of ``preds.boxes``, ``preds.scores`` and ``preds.labels`` are not of the same length
            ValueError:
                If any of ``target.boxes`` and ``target.labels`` are not of the same length
            ValueError:
                If any box is not type float and of length 4
            ValueError:
                If any class is not type int and of length 1
            ValueError:
                If any score is not type float and of length 1

        """
        _input_validator(preds, target, iou_type=self.iou_type)

        img_idx_offset = self._num_images.item()

        # Track current RLE lengths for mask offset calculation (includes pending list items)
        det_rle_len = self.detection_mask_rle.numel() + sum(t.numel() for t in self._detection_mask_rle_list)
        gt_rle_len = self.groundtruth_mask_rle.numel() + sum(t.numel() for t in self._groundtruth_mask_rle_list)

        for i, item in enumerate(preds):
            img_idx = img_idx_offset + i
            bbox_detection, mask_detection = _get_safe_item_values(
                iou_type=self.iou_type,
                box_format=self.box_format,
                max_detection_thresholds=self.max_detection_thresholds,
                coco_backend=self._coco_backend,
                item=item,
                warn=self.warn_on_many_detections,
            )
            if bbox_detection is not None and bbox_detection.numel() > 0:
                n = bbox_detection.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=bbox_detection.dtype, device=bbox_detection.device)
                indexed_boxes = torch.cat([img_idx_col, bbox_detection], dim=1)
                self._detection_box_list.append(indexed_boxes)
            if "segm" in self.iou_type and mask_detection is not None and len(mask_detection) > 0:
                # Convert RLE mask tuples to indexed tensors
                rle_tensor, meta_tensor = self._masks_to_indexed_tensors(mask_detection, img_idx, det_rle_len)
                if rle_tensor.numel() > 0:
                    self._detection_mask_rle_list.append(rle_tensor)
                    self._detection_mask_meta_list.append(meta_tensor)
                    det_rle_len += rle_tensor.numel()

            labels = item["labels"]
            if labels.numel() > 0:
                n = labels.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=labels.dtype, device=labels.device)
                indexed_labels = torch.cat([img_idx_col, labels.unsqueeze(1)], dim=1)
                self._detection_labels_list.append(indexed_labels.to(self.detection_labels.dtype))

            scores = item["scores"]
            if scores.numel() > 0:
                n = scores.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=scores.dtype, device=scores.device)
                indexed_scores = torch.cat([img_idx_col, scores.unsqueeze(1)], dim=1)
                self._detection_scores_list.append(indexed_scores)

        for i, item in enumerate(target):
            img_idx = img_idx_offset + i
            bbox_groundtruth, mask_groundtruth = _get_safe_item_values(
                self.iou_type,
                self.box_format,
                self.max_detection_thresholds,
                self._coco_backend,
                item,
            )
            if bbox_groundtruth is not None and bbox_groundtruth.numel() > 0:
                n = bbox_groundtruth.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=bbox_groundtruth.dtype, device=bbox_groundtruth.device)
                indexed_boxes = torch.cat([img_idx_col, bbox_groundtruth], dim=1)
                self._groundtruth_box_list.append(indexed_boxes)
            if "segm" in self.iou_type and mask_groundtruth is not None and len(mask_groundtruth) > 0:
                # Convert RLE mask tuples to indexed tensors
                rle_tensor, meta_tensor = self._masks_to_indexed_tensors(mask_groundtruth, img_idx, gt_rle_len)
                if rle_tensor.numel() > 0:
                    self._groundtruth_mask_rle_list.append(rle_tensor)
                    self._groundtruth_mask_meta_list.append(meta_tensor)
                    gt_rle_len += rle_tensor.numel()

            labels = item["labels"]
            if labels.numel() > 0:
                n = labels.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=labels.dtype, device=labels.device)
                indexed_labels = torch.cat([img_idx_col, labels.unsqueeze(1)], dim=1).to(self.groundtruth_labels.dtype)
                self._groundtruth_labels_list.append(indexed_labels)

            crowds = item.get("iscrowd", torch.zeros_like(item["labels"]))
            if crowds.numel() > 0:
                n = crowds.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=crowds.dtype, device=crowds.device)
                indexed_crowds = torch.cat([img_idx_col, crowds.unsqueeze(1)], dim=1).to(self.groundtruth_crowds.dtype)
                self._groundtruth_crowds_list.append(indexed_crowds)

            area = item.get("area", torch.zeros_like(item["labels"], dtype=torch.float))
            if area.numel() > 0:
                n = area.shape[0]
                img_idx_col = torch.full((n, 1), img_idx, dtype=area.dtype, device=area.device)
                indexed_area = torch.cat([img_idx_col, area.unsqueeze(1)], dim=1)
                self._groundtruth_area_list.append(indexed_area)

        # Update image counter
        self._num_images += len(preds)

    def compute(self) -> dict:
        """Computes the metric."""
        # Finalize list accumulators into tensor states before computing
        self._finalize_lists()
        num_images = int(self._num_images.item())

        # Convert indexed tensors back to lists for COCO backend
        groundtruth_labels_list = [t.long() for t in self._indexed_tensor_to_list(self.groundtruth_labels, num_images)]
        groundtruth_box_list = (
            self._indexed_tensor_to_list(self.groundtruth_box, num_images) if "bbox" in self.iou_type else []
        )
        groundtruth_crowds_list = self._indexed_tensor_to_list(self.groundtruth_crowds, num_images)
        groundtruth_area_list = self._indexed_tensor_to_list(self.groundtruth_area, num_images)
        detection_labels_list = [t.long() for t in self._indexed_tensor_to_list(self.detection_labels, num_images)]
        detection_box_list = (
            self._indexed_tensor_to_list(self.detection_box, num_images) if "bbox" in self.iou_type else []
        )
        detection_scores_list = self._indexed_tensor_to_list(self.detection_scores, num_images)

        # Reconstruct mask tuples from indexed tensors
        groundtruth_mask_list = (
            self._reconstruct_masks_from_tensors(self.groundtruth_mask_rle, self.groundtruth_mask_meta, num_images)
            if "segm" in self.iou_type
            else []
        )
        detection_mask_list = (
            self._reconstruct_masks_from_tensors(self.detection_mask_rle, self.detection_mask_meta, num_images)
            if "segm" in self.iou_type
            else []
        )

        return _calculate_map_with_coco(
            self._coco_backend,
            groundtruth_labels_list,
            groundtruth_box_list,
            groundtruth_mask_list,
            groundtruth_crowds_list,
            groundtruth_area_list,
            detection_labels_list,
            detection_box_list,
            detection_mask_list,
            detection_scores_list,
            self.iou_type,
            self.average,
            self.iou_thresholds,
            self.rec_thresholds,
            self.max_detection_thresholds,
            self.class_metrics,
            self.extended_summary,
        )

    def plot(
        self, val: Optional[Union[dict[str, Tensor], Sequence[dict[str, Tensor]]]] = None, ax: Optional[_AX_TYPE] = None
    ) -> _PLOT_OUT_TYPE:
        """Plot a single or multiple values from the metric.

        Args:
            val: Either a single result from calling `metric.forward` or `metric.compute` or a list of these results.
                If no value is provided, will automatically call `metric.compute` and plot that result.
            ax: An matplotlib axis object. If provided will add plot to that axis

        Returns:
            Figure object and Axes object

        Raises:
            ModuleNotFoundError:
                If `matplotlib` is not installed

        .. plot::
            :scale: 75

            >>> from torch import tensor
            >>> from torchmetrics.detection.mean_ap import MeanAveragePrecision
            >>> preds = [dict(
            ...     boxes=tensor([[258.0, 41.0, 606.0, 285.0]]),
            ...     scores=tensor([0.536]),
            ...     labels=tensor([0]),
            ... )]
            >>> target = [dict(
            ...     boxes=tensor([[214.0, 41.0, 562.0, 285.0]]),
            ...     labels=tensor([0]),
            ... )]
            >>> metric = MeanAveragePrecision()
            >>> metric.update(preds, target)
            >>> fig_, ax_ = metric.plot()

        .. plot::
            :scale: 75

            >>> # Example plotting multiple values
            >>> import torch
            >>> from torchmetrics.detection.mean_ap import MeanAveragePrecision
            >>> preds = lambda: [dict(
            ...     boxes=torch.tensor([[258.0, 41.0, 606.0, 285.0]]) + torch.randint(10, (1,4)),
            ...     scores=torch.tensor([0.536]) + 0.1*torch.rand(1),
            ...     labels=torch.tensor([0]),
            ... )]
            >>> target = [dict(
            ...     boxes=torch.tensor([[214.0, 41.0, 562.0, 285.0]]),
            ...     labels=torch.tensor([0]),
            ... )]
            >>> metric = MeanAveragePrecision()
            >>> vals = []
            >>> for _ in range(20):
            ...     vals.append(metric(preds(), target))
            >>> fig_, ax_ = metric.plot(vals)

        """
        return self._plot(val, ax)

    # --------------------
    # specialized synchronization and apply functions for this metric
    # --------------------

    def reset(self) -> None:
        """Reset metric state and internal list accumulators."""
        super().reset()
        self._init_list_accumulators()

    def _apply(self, fn: Callable) -> torch.nn.Module:  # type: ignore[override]
        """Custom apply function."""
        return super()._apply(fn)

    def sync(
        self,
        dist_sync_fn: Optional[Callable] = None,
        process_group: Optional[Any] = None,
        should_sync: bool = True,
        distributed_available: Optional[Callable] = None,
    ) -> None:
        """Sync metric state across processes.

        Finalizes list accumulators before sync so that the base class cache captures
        the full state. This ensures unsync() correctly restores the pre-sync state.

        """
        # Finalize list accumulators BEFORE the base class caches state.
        # This is critical: the base class caches state before calling _sync_dist,
        # so we need to ensure tensor states contain all data before caching.
        self._finalize_lists()
        super().sync(
            dist_sync_fn=dist_sync_fn,
            process_group=process_group,
            should_sync=should_sync,
            distributed_available=distributed_available,
        )

    def _sync_dist(self, dist_sync_fn: Optional[Callable] = None, process_group: Optional[Any] = None) -> None:
        """Custom sync function.

        Manually gathers indexed tensors (which have variable sizes per rank) and concatenates them.
        The base class _sync_dist would try to torch.stack gathered tensors, which fails when
        ranks have different numbers of detections.

        """
        # Finalize list accumulators into tensor states before syncing.
        # This is typically already called by sync(), but we keep it here for safety
        # in case _sync_dist is called directly.
        self._finalize_lists()

        world_size = dist.get_world_size(group=process_group)
        if world_size <= 1:
            return

        # Gather image counts from all ranks to compute offsets
        local_count = self._num_images.clone()
        counts_list = [torch.zeros_like(local_count) for _ in range(world_size)]
        dist.all_gather(counts_list, local_count, group=process_group)
        counts_values = [c.item() for c in counts_list]

        rank = dist.get_rank(group=process_group)
        img_offset = sum(counts_values[:rank])

        # Offset image indices before gather so they're globally unique after cat
        if img_offset > 0:
            for attr in (
                "detection_box",
                "detection_scores",
                "detection_labels",
                "groundtruth_box",
                "groundtruth_labels",
                "groundtruth_crowds",
                "groundtruth_area",
            ):
                tensor = getattr(self, attr)
                if tensor.numel() > 0:
                    # motivation: if sync is called multiple times (sync / unsync),
                    # we need to clone the tensor before modifying it to avoid
                    # in-place changes
                    tensor = tensor.clone()
                    tensor[:, 0] += img_offset
                    setattr(self, attr, tensor)

        # Manually gather and cat indexed tensors (base class would try torch.stack which fails)
        for attr in (
            "detection_box",
            "detection_scores",
            "detection_labels",
            "groundtruth_box",
            "groundtruth_labels",
            "groundtruth_crowds",
            "groundtruth_area",
        ):
            tensor = getattr(self, attr)
            num_cols = tensor.shape[1]

            # Gather sizes first to determine max size for padding
            local_size = torch.tensor([tensor.shape[0]], device=tensor.device, dtype=torch.long)
            sizes_list = [torch.zeros_like(local_size) for _ in range(world_size)]
            dist.all_gather(sizes_list, local_size, group=process_group)
            sizes = [s.item() for s in sizes_list]
            max_size = max(sizes) if sizes else 0

            if max_size > 0:
                # Pad tensor to max_size (all_gather requires equal sizes)
                padded = torch.zeros(max_size, num_cols, device=tensor.device, dtype=tensor.dtype)
                if tensor.shape[0] > 0:
                    padded[: tensor.shape[0]] = tensor

                # Gather padded tensors
                gathered = [torch.zeros_like(padded) for _ in range(world_size)]
                dist.all_gather(gathered, padded, group=process_group)

                # Slice to original sizes and concatenate
                sliced = [gathered[i][: sizes[i]] for i in range(world_size)]
                setattr(self, attr, torch.cat(sliced, dim=0))

        # Sum _num_images across ranks
        dist.all_reduce(self._num_images, op=dist.ReduceOp.SUM, group=process_group)

        # Sync mask tensors for segm
        if "segm" in self.iou_type:
            self.detection_mask_rle, self.detection_mask_meta = self._gather_and_sync_mask_tensors(
                self.detection_mask_rle,
                self.detection_mask_meta,
                img_offset,
                world_size,
                process_group,
                self.device,
            )
            self.groundtruth_mask_rle, self.groundtruth_mask_meta = self._gather_and_sync_mask_tensors(
                self.groundtruth_mask_rle,
                self.groundtruth_mask_meta,
                img_offset,
                world_size,
                process_group,
                self.device,
            )

    @staticmethod
    def _gather_and_sync_mask_tensors(
        rle_tensor: Tensor,
        meta_tensor: Tensor,
        img_offset: int,
        world_size: int,
        process_group: Optional[Any] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Gather and sync mask RLE and meta tensors across ranks.

        Handles offsetting of:
        - img_idx column (column 0 of meta tensor) by cumulative image counts
        - start_offset column (column 4 of meta tensor) by cumulative RLE byte counts

        Args:
            rle_tensor: 1D uint8 tensor of RLE bytes for this rank.
            meta_tensor: [N, 6] tensor with mask metadata for this rank.
            img_offset: Image index offset for this rank (already applied to other tensors).
            world_size: Number of distributed processes.
            process_group: Process group for distributed operations.
            device: Device to use for tensor allocations (required for NCCL backend).

        Returns:
            Tuple of (synced_rle_tensor, synced_meta_tensor) after gathering from all ranks.

        """
        rank = dist.get_rank(group=process_group)

        # Determine device: use explicit device, fall back to tensor device
        if device is None:
            device = rle_tensor.device

        # Move tensors to correct device if needed
        if rle_tensor.device != device:
            rle_tensor = rle_tensor.to(device)
        if meta_tensor.device != device:
            meta_tensor = meta_tensor.to(device)

        # Gather RLE sizes to compute byte offsets
        local_rle_size = torch.tensor([rle_tensor.numel()], device=device, dtype=torch.long)
        rle_sizes_list = [torch.zeros_like(local_rle_size) for _ in range(world_size)]
        dist.all_gather(rle_sizes_list, local_rle_size, group=process_group)
        rle_sizes = [s.item() for s in rle_sizes_list]
        rle_offset = sum(rle_sizes[:rank])

        # Clone meta tensor to avoid mutating the original before gather
        meta_tensor = meta_tensor.clone()

        # Offset meta tensor: img_idx (col 0) and start_offset (col 4)
        if meta_tensor.numel() > 0:
            if img_offset > 0:
                meta_tensor[:, 0] += img_offset
            if rle_offset > 0:
                meta_tensor[:, 4] += rle_offset

        # Gather RLE tensor (1D uint8)
        max_rle_size = max(rle_sizes) if rle_sizes else 0
        if max_rle_size > 0:
            padded_rle = torch.zeros(max_rle_size, device=device, dtype=rle_tensor.dtype)
            if rle_tensor.numel() > 0:
                padded_rle[: rle_tensor.numel()] = rle_tensor

            gathered_rle = [torch.zeros_like(padded_rle) for _ in range(world_size)]
            dist.all_gather(gathered_rle, padded_rle, group=process_group)

            sliced_rle = [gathered_rle[i][: rle_sizes[i]] for i in range(world_size)]
            rle_tensor = torch.cat(sliced_rle, dim=0)

        # Gather meta tensor ([N, 6])
        local_meta_size = torch.tensor([meta_tensor.shape[0]], device=device, dtype=torch.long)
        meta_sizes_list = [torch.zeros_like(local_meta_size) for _ in range(world_size)]
        dist.all_gather(meta_sizes_list, local_meta_size, group=process_group)
        meta_sizes = [s.item() for s in meta_sizes_list]
        max_meta_size = max(meta_sizes) if meta_sizes else 0

        if max_meta_size > 0:
            padded_meta = torch.zeros(max_meta_size, 6, device=device, dtype=meta_tensor.dtype)
            if meta_tensor.shape[0] > 0:
                padded_meta[: meta_tensor.shape[0]] = meta_tensor

            gathered_meta = [torch.zeros_like(padded_meta) for _ in range(world_size)]
            dist.all_gather(gathered_meta, padded_meta, group=process_group)

            sliced_meta = [gathered_meta[i][: meta_sizes[i]] for i in range(world_size)]
            meta_tensor = torch.cat(sliced_meta, dim=0)

        return rle_tensor, meta_tensor
