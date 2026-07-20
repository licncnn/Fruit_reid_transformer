# encoding: utf-8

import json
import os
import os.path as osp
import random

from .bases import BaseImageDataset


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# 将纯数字身份按数值排序，非数字身份按字符串排序，避免出现 1、10、2 的顺序。
def _identity_key(identity):
    try:
        return 0, int(identity)
    except ValueError:
        return 1, identity


# 苹果ReID数据集解析类：读取身份文件夹和JSON划分，生成训练、查询和候选库记录。
class AppleReID(BaseImageDataset):
    dataset_dir = 'apple350'

    def __init__(
        self,
        root='',
        verbose=True,
        pid_begin=0,
        split_file='',
        eval_split='test',
        support_per_id=1,
        query_seed=42,
        **kwargs
    ):
        super(AppleReID, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.images_dir = osp.join(self.dataset_dir, 'images')
        self.split_file = self._resolve_split_file(root, split_file)
        self.eval_split = str(eval_split or 'test').lower()
        self.support_per_id = int(support_per_id)
        self.query_seed = int(query_seed)
        self.pid_begin = pid_begin

        # 依次检查路径、扫描每个身份文件夹、读取身份不重叠的划分文件。
        self._check_before_run()
        self.identity_to_paths = self._scan_identity_dirs()
        self.split_ids = self._load_split_ids()

        # 训练身份会重新映射为从0开始的连续标签，供分类层和交叉熵损失使用。
        train = self._process_train(self.split_ids['train'])
        # 该数据类按 support_per_id 构造固定gallery；逐图像留一评估由独立脚本完成。
        query, gallery = self._process_eval(self.split_ids[self.eval_split])

        if verbose:
            print("=> AppleReID loaded")
            print("   split file: {}".format(self.split_file))
            print("   eval split: {}".format(self.eval_split))
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    # 将配置中的相对/绝对划分文件路径解析为实际JSON路径。
    def _resolve_split_file(self, root, split_file):
        if split_file:
            if osp.isabs(split_file):
                return split_file
            root_candidate = osp.join(root, split_file)
            if osp.exists(root_candidate):
                return root_candidate
            return osp.join(self.dataset_dir, split_file)
        return osp.join(self.dataset_dir, 'splits', 'apple350_metric_split_seed42.json')

    # 在正式读取前检查数据目录、图像目录、划分文件和协议参数是否合法。
    def _check_before_run(self):
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.images_dir):
            raise RuntimeError("'{}' is not available".format(self.images_dir))
        if not osp.exists(self.split_file):
            raise RuntimeError("'{}' is not available".format(self.split_file))
        if self.eval_split not in {'val', 'test'}:
            raise RuntimeError("eval_split must be 'val' or 'test', got '{}'".format(self.eval_split))
        if self.support_per_id < 1:
            raise RuntimeError("support_per_id must be >= 1")

    # 扫描 images 下的身份子文件夹，建立“身份字符串 → 该身份全部图像路径”映射。
    def _scan_identity_dirs(self):
        identity_to_paths = {}
        for entry in sorted(os.listdir(self.images_dir), key=_identity_key):
            identity_dir = osp.join(self.images_dir, entry)
            if not osp.isdir(identity_dir):
                continue
            image_paths = [
                osp.join(identity_dir, name)
                for name in sorted(os.listdir(identity_dir))
                if osp.isfile(osp.join(identity_dir, name)) and osp.splitext(name)[1].lower() in IMAGE_EXTENSIONS
            ]
            if image_paths:
                identity_to_paths[str(entry)] = image_paths
        if not identity_to_paths:
            raise RuntimeError("No identity images found in '{}'".format(self.images_dir))
        return identity_to_paths

    # 从JSON中读取train/val/test身份列表；这里只划分身份，不直接加载图像像素。
    def _load_split_ids(self):
        with open(self.split_file, 'r', encoding='utf-8') as handle:
            payload = json.load(handle)
        split_ids = {}
        for split_name in ('train', 'val', 'test'):
            ids = payload.get(split_name)
            if not isinstance(ids, list) or not ids:
                raise RuntimeError("Split file '{}' misses non-empty '{}' list".format(self.split_file, split_name))
            split_ids[split_name] = [str(identity) for identity in ids]
        return split_ids

    def _paths_for_ids(self, identities):
        missing = [identity for identity in identities if identity not in self.identity_to_paths]
        if missing:
            raise RuntimeError("Split file references missing identities: {}".format(missing[:10]))
        return {identity: self.identity_to_paths[identity] for identity in identities}

    # 将训练身份及其所有图像转换为ReID统一记录格式。
    def _process_train(self, identities):
        identity_paths = self._paths_for_ids(identities)
        pid2label = {pid: label for label, pid in enumerate(sorted(identity_paths.keys(), key=_identity_key))}
        dataset = []
        for pid in sorted(identity_paths.keys(), key=_identity_key):
            for frame_index, img_path in enumerate(identity_paths[pid]):
                camid = frame_index % 2
                dataset.append((img_path, self.pid_begin + pid2label[pid], camid, 1))
        return dataset

    # 对每个评估身份随机选 support_per_id 张作为gallery，其余图像作为query。
    # query_seed只固定这一步的图像角色划分，不影响模型参数初始化。
    def _process_eval(self, identities):
        identity_paths = self._paths_for_ids(identities)
        pid2label = {pid: label for label, pid in enumerate(sorted(identity_paths.keys(), key=_identity_key))}
        rng = random.Random(self.query_seed)
        query = []
        gallery = []
        skipped = []

        for pid in sorted(identity_paths.keys(), key=_identity_key):
            image_paths = list(identity_paths[pid])
            if len(image_paths) <= self.support_per_id:
                skipped.append(pid)
                continue
            rng.shuffle(image_paths)
            support_paths = image_paths[:self.support_per_id]
            query_paths = image_paths[self.support_per_id:]
            label = self.pid_begin + pid2label[pid]
            for img_path in support_paths:
                gallery.append((img_path, label, 1, 1))
            for img_path in query_paths:
                query.append((img_path, label, 0, 1))

        if skipped:
            print("{} identities skipped because they have <= support_per_id images".format(len(skipped)))
        if not query or not gallery:
            raise RuntimeError("AppleReID eval split '{}' produced empty query/gallery".format(self.eval_split))
        return query, gallery
