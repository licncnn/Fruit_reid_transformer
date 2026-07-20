# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

# 将 defaults.py 中创建的总配置对象 _C 对外重命名为 cfg。
# train.py 中的 ``from config import cfg`` 最终就是从这里取得同一个配置对象。
from .defaults import _C as cfg

# 测试代码保留的别名；它与 cfg 默认指向同一个 _C，而不是重新复制一份配置。
from .defaults import _C as cfg_test
