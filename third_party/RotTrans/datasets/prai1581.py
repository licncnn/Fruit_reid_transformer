"""
@author:  sherlock
@contact: sherlockliao01@gmail.com

@author: Chen Shuoyi
@contact: chenshuoyi@whu.edu.cn
"""

import glob
import os
import os.path as osp
import pickle
from .bases import BaseImageDataset


class PRAI1581(BaseImageDataset):

    def __init__(self, root='/data0/ReIDData/',
                 verbose=False, **kwargs):
        super(PRAI1581, self).__init__()
        candidates = [
            root,
            osp.join(root, 'PRAI-1581'),
            osp.join(root, 'PRAI-1581', 'PRAI-1581'),
        ]
        self.raw_dir = next((path for path in candidates if osp.exists(osp.join(path, 'partitions.pkl'))), None)
        if self.raw_dir is not None:
            self.dataset_dir = self.raw_dir
            self.image_dir = osp.join(self.raw_dir, 'images')
            self.partition_file = osp.join(self.raw_dir, 'partitions.pkl')
            with open(self.partition_file, 'rb') as partition_stream:
                partitions = pickle.load(partition_stream)

            train = self._process_names(self.image_dir, partitions['train_im_names'], relabel=True)
            test_query_names = [
                name for name, mark in zip(partitions['test_im_names'], partitions['test_marks']) if int(mark) == 0
            ]
            test_gallery_names = [
                name for name, mark in zip(partitions['test_im_names'], partitions['test_marks']) if int(mark) == 1
            ]
            query = self._process_names(self.image_dir, test_query_names, relabel=False)
            gallery = self._process_names(self.image_dir, test_gallery_names, relabel=False)
        else:
            self.dataset_dir = osp.join(root, 'PRAI-1581', 'partition')

            self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
            self.query_dir = osp.join(self.dataset_dir, 'query')
            self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')

            self._check_before_run()

            train = self._process_dir(self.train_dir, relabel=True)
            query = self._process_dir(self.query_dir, relabel=False)
            gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            print("=> PRAI1581 loaded")
            self.print_dataset_statistics(train, query, gallery)

        self.train = train
        self.query = query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(
            self.train)
        self.num_query_pids, self.num_query_imgs, self.num_query_cams, self.num_train_vids = self.get_imagedata_info(
            self.query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_train_vids = self.get_imagedata_info(
            self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.query_dir):
            raise RuntimeError("'{}' is not available".format(self.query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self.gallery_dir))


    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))

        pid_container = set()
        for img_path in sorted(img_paths):
            img_name = os.path.basename(img_path)
            name = img_name.split('_')
            pid = int(name[0])
            if pid == -1: continue  # junk images are just ignored
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            img_name = os.path.basename(img_path)
            name = img_name.split('_')
            pid = int(name[0])
            camid = int(name[1])
            if pid == -1: continue  # junk images are just ignored
            assert 0 <= pid <= 1580  # pid == 0 means background
            assert 1 <= camid <= 2
            camid -= 1  # index starts from 0
            if relabel: pid = pid2label[pid]

            dataset.append((img_path, pid, camid, 1))
        return dataset

    def _process_names(self, image_dir, image_names, relabel=False):
        pid_container = set()
        for img_name in sorted(image_names):
            name = osp.basename(img_name).split('_')
            pid = int(name[0])
            if pid == -1:
                continue
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(sorted(pid_container))}
        dataset = []
        for img_name in sorted(image_names):
            image_name = osp.basename(img_name)
            name = image_name.split('_')
            pid = int(name[0])
            camid = int(name[1])
            if pid == -1:
                continue
            camid -= 1
            if relabel:
                pid = pid2label[pid]
            dataset.append((osp.join(image_dir, image_name), pid, camid, 1))
        return dataset
