# encoding: utf-8

import json
import os.path as osp

from .bases import BaseImageDataset


class AppleManifestReID(BaseImageDataset):
    dataset_dir = "apple350"

    def __init__(self, root="", verbose=True, pid_begin=0, split_file="", eval_split="mixed", **kwargs):
        super(AppleManifestReID, self).__init__()
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.split_file = self._resolve_split_file(root, split_file)
        self.eval_split = str(eval_split or "mixed").lower()
        self.pid_begin = pid_begin

        if not osp.exists(self.split_file):
            raise RuntimeError("'{}' is not available".format(self.split_file))
        with open(self.split_file, "r", encoding="utf-8") as handle:
            self.payload = json.load(handle)

        train = self._process_train(self.payload["train"])
        query, gallery = self._process_eval(self.eval_split)

        if verbose:
            print("=> AppleManifestReID loaded")
            print("   split file: {}".format(self.split_file))
            print("   eval split: {}".format(self.eval_split))
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_query_vids = self.get_imagedata_info(self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _resolve_split_file(self, root, split_file):
        if not split_file:
            return osp.join(self.dataset_dir, "splits", "apple350_normal_hard_eval_seed42.json")
        if osp.isabs(split_file):
            return split_file
        root_candidate = osp.join(root, split_file)
        if osp.exists(root_candidate):
            return root_candidate
        return osp.join(self.dataset_dir, split_file)

    def _label_map(self, records):
        pids = sorted({str(record["pid"]) for record in records})
        return {pid: self.pid_begin + label for label, pid in enumerate(pids)}

    def _process_train(self, records):
        pid2label = self._label_map(records)
        dataset = []
        per_pid_counts = {}
        for record in records:
            pid = str(record["pid"])
            frame_index = per_pid_counts.get(pid, 0)
            per_pid_counts[pid] = frame_index + 1
            dataset.append((record["path"], pid2label[pid], frame_index % 2, 1))
        return dataset

    def _process_eval(self, eval_split):
        eval_payload = self.payload["eval"]
        if eval_split == "mixed":
            query_records = eval_payload["normal"]["query"] + eval_payload["hard"]["query"]
            gallery_records = eval_payload["normal"]["gallery"] + eval_payload["hard"]["gallery"]
        elif eval_split in eval_payload:
            query_records = eval_payload[eval_split]["query"]
            gallery_records = eval_payload[eval_split]["gallery"]
        else:
            raise RuntimeError("eval_split must be one of normal, hard, mixed; got '{}'".format(eval_split))

        pid2label = self._label_map(query_records + gallery_records)
        query = [(record["path"], pid2label[str(record["pid"])], 0, 1) for record in query_records]
        gallery = [(record["path"], pid2label[str(record["pid"])], 1, 1) for record in gallery_records]
        if not query or not gallery:
            raise RuntimeError("Manifest eval split '{}' produced empty query/gallery".format(eval_split))
        return query, gallery
