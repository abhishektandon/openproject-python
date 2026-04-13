from easydict import EasyDict as edict

# python train_v2.py configs/01_palmprint
# make training faster
# our RAM is 256G
# mount -t tmpfs -o size=140G  tmpfs /train_tmp

config = edict()
config.margin_list = (1.0, 0.5, 0.0)
config.network = "r18"
config.resume = False
config.output = None
config.embedding_size = 512
config.sample_rate = 1.0
config.fp16 = True
config.momentum = 0.9
config.weight_decay = 5e-4
config.batch_size = 128
config.lr = 0.01
config.verbose = 2000
config.dali = False

config.rec = "/home/ajitvr/zahir.khan/abhishek/datasets/palmprint_eval/tonji_diffpalm_112x112"
config.num_classes = 1200
config.num_image = 24000
config.num_epoch = 20
config.warmup_epoch = 0
# config.val_targets = ['lfw', 'cfp_fp', "agedb_30"]
config.using_wandb = False
