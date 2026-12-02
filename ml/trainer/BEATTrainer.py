# -*- coding: utf-8 -*-
"""Trainer for BEATPulseFormer and BEATBlinkMoEPulseFormer.

PulseFormerTrainer를 상속하고 다음만 다르다:
  1. 모델: MODEL.NAME 이 'BEATPulseFormer' 또는 'BEATBlinkMoEPulseFormer'
  2. 손실: L_wave + 0.1 L_spec + lambda(step) L_MPPL  (BEAT, ml/loss/BEATLoss.py)
  3. BlinkMoE 모델은 dataloader 5-tuple의 p(t)를 받고, epoch마다 gate 통계를 기록한다.

그대로인 것: Adam(LR) + OneCycleLR(step마다), EPOCHS, BATCH_SIZE, epoch마다 저장,
validation 손실(z-정규화 MSE = L_wave)로 best epoch 선택, test/평가 코드.
두 모델은 같은 시점(부모 생성자 직후)의 RNG에서 만들어지므로 같은 seed에서
BEAT와 BEAT+BlinkMoE expert의 초기값이 같다.
"""
import os

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from ml.loss.BEATLoss import BEATLoss, waveform_loss
from ml.models.BEATPulseFormer import BEATBlinkMoEPulseFormer, BEATPulseFormer
from ml.trainer.PulseFormerTrainer import PulseFormerTrainer

BLINK_MODELS = ('BEATBlinkMoEPulseFormer',)


class BEATTrainer(PulseFormerTrainer):
    def __init__(self, config, data_loader, trainer_params):
        super().__init__(config, data_loader, trainer_params)
        if config.NUM_OF_GPU_TRAIN > 1:
            raise ValueError('BEATTrainer supports NUM_OF_GPU_TRAIN = 1 only')
        frames = config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH
        self.use_blink = config.MODEL.NAME in BLINK_MODELS
        if self.use_blink:
            self.model = BEATBlinkMoEPulseFormer(
                config.MODEL.BEAT, frames=frames,
                gate_hidden=config.MODEL.GATE_HIDDEN, gate_layers=config.MODEL.GATE_LAYERS,
                gate_head=config.MODEL.GATE_HEAD, gate_mode=config.MODEL.GATE_MODE,
                gate_residual=config.MODEL.GATE_RESIDUAL).to(self.device)
        else:
            self.model = BEATPulseFormer(config.MODEL.BEAT, frames=frames).to(self.device)
        self.criterion = BEATLoss(config.MODEL.BEAT, fs=config.TRAIN.DATA.FS, length=frames).to(self.device)
        print(f'[{config.MODEL.NAME}] params {sum(p.numel() for p in self.model.parameters()):,}')

        # 부모가 만든 optimizer는 PulseFormer 파라미터를 가리키므로 다시 만든다(설정은 동일).
        if config.TOOLBOX_MODE == "train_and_test":
            self.optimizer = optim.Adam(self.model.parameters(), lr=config.TRAIN.LR)
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS,
                steps_per_epoch=len(data_loader["train"]))
        self.gate_log_path = os.path.join(self.log_training_dir, f'cv{self.cv_split}_gate_log.csv')

    # batch: (data, labels, [blink,] filename, chunk_id)
    def _forward(self, batch):
        et = batch[0][0].to(self.device)
        imu = batch[0][1].to(self.device)
        if self.use_blink:
            blink = batch[2].to(self.device)
            pred, gate = self.model(et, imu, blink, return_gate=True)
            return pred, gate, blink
        return self.model(et, imu), None, None

    def _ids(self, batch):
        return (batch[3], batch[4]) if self.use_blink else (batch[2], batch[3])

    def train(self, data_loader):
        if data_loader["train"] is None:
            raise ValueError("No data for train")
        if self.config.LABEL_SIGNALS[0] == 'classhr':
            raise ValueError("BEAT loss expects a PPG waveform label")
        steps_per_epoch = len(data_loader["train"])
        global_step = 0
        mean_training_losses, mean_valid_losses, lrs = [], [], []
        if self.use_blink:
            with open(self.gate_log_path, 'w') as f:
                f.write('epoch,g_mean,g_std,corr_g_p,expert_div_pct,valid_wave\n')

        for epoch in range(self.max_epoch_num):
            print(f"\n====Training Epoch: {epoch}====")
            train_loss, g_stats = [], []
            self.model.train()
            tbar = tqdm(data_loader["train"], ncols=100)
            for idx, batch in enumerate(tbar):
                tbar.set_description("Train epoch %s" % epoch)
                label = batch[1][0].to(self.device)
                pred, gate, blink = self._forward(batch)
                w_mppl = self.criterion.mppl_weight(global_step, steps_per_epoch)
                terms = self.criterion(pred, label, w_mppl)
                loss = terms['total']
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'non-finite loss at epoch {epoch}, step {idx}: '
                                             f'{ {k: float(v) for k, v in terms.items()} }')
                train_loss.append(loss.item())
                if gate is not None:
                    g_stats.append(self._gate_stats(gate, blink))

                lrs.append(self.scheduler.get_last_lr())
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()
                global_step += 1
                tbar.set_postfix(loss=f"{loss.item():.3f}", wave=f"{terms['waveform'].item():.3f}",
                                 mppl_w=f"{w_mppl:.2f}")

            mean_training_losses.append(np.mean(train_loss))
            self.save_model(self.model_dir, self.model, self.cv_split, epoch)

            valid_loss = None
            if not self.config.TEST.USE_LAST_EPOCH:
                valid_loss = self.valid(data_loader)
                mean_valid_losses.append(valid_loss)
                print('validation loss (waveform): ', valid_loss)
                if self.min_valid_loss is None or valid_loss < self.min_valid_loss:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))
            if self.use_blink:
                self._log_gate(epoch, g_stats, valid_loss)

        if not self.config.TEST.USE_LAST_EPOCH:
            print("Best trained epoch: {}, min_val_loss: {}".format(self.best_epoch, self.min_valid_loss))
        if self.config.TRAIN.PLOT_LOSSES_AND_LR:
            self.plot_losses_and_lrs(mean_training_losses, mean_valid_losses, lrs, self.config,
                                     self.log_training_dir, self.cv_split)
        np.save(self.log_training_dir + f'/cv{self.cv_split}_best_epoch.npy', np.asarray(self.best_epoch))

    def valid(self, data_loader):
        """Best epoch 선택은 BEAT와 같이 waveform 손실(z-정규화 MSE)만 사용."""
        if data_loader["valid"] is None:
            raise ValueError("No data for valid")
        print("\n====Validating===")
        valid_loss = []
        self.model.eval()
        with torch.no_grad():
            vbar = tqdm(data_loader["valid"], ncols=80)
            for batch in vbar:
                vbar.set_description("Validation")
                label = batch[1][0].to(self.device)
                pred, _, _ = self._forward(batch)
                valid_loss.append(waveform_loss(pred, label).item())
                vbar.set_postfix(loss=valid_loss[-1])
        return float(np.mean(valid_loss))

    def test(self, data_loader):
        if data_loader["test"] is None:
            raise ValueError("No data for test")
        print("\n===Testing===")
        model_path, used_epoch = self.get_model_path(self.config, self.model_dir, self.log_training_dir,
                                                     self.cv_split, self.max_epoch_num, self.best_epoch)
        self.model.load_state_dict(torch.load(model_path, weights_only=True))
        self.model = self.model.to(self.config.DEVICE)
        self.model.eval()

        predictions = {ls: {} for ls in self.config.LABEL_SIGNALS}
        labels = {ls: {} for ls in self.config.LABEL_SIGNALS}
        key = self.config.LABEL_SIGNALS[0]
        with torch.no_grad():
            for batch in tqdm(data_loader["test"], ncols=80):
                pred, _, _ = self._forward(batch)
                label = pred if self.no_labels else batch[1][0].to(self.config.DEVICE)
                filenames, chunk_ids = self._ids(batch)
                for idx in range(pred.shape[0]):
                    subj_index, sort_index = filenames[idx], int(chunk_ids[idx])
                    if subj_index not in predictions[key]:
                        for ls in self.config.LABEL_SIGNALS:
                            predictions[ls][subj_index] = dict()
                            labels[ls][subj_index] = dict()
                    predictions[key][subj_index][sort_index] = pred[idx]
                    labels[key][subj_index][sort_index] = label[idx]
        return self.evaluate_predictions(predictions, labels, self.config, self.log_testing_dir, self.cv_split,
                                         used_epoch, self.test_metrics, self.fig_all, self.spec_all)

    # ------------------------------------------------------------------ gate
    @staticmethod
    @torch.no_grad()
    def _gate_stats(gate, blink):
        g, p = gate.detach().float().flatten(), blink.detach().float().flatten()
        corr = float(torch.corrcoef(torch.stack([g, p]))[0, 1]) if g.std() > 1e-6 and p.std() > 1e-6 else np.nan
        return float(g.mean()), float(g.std()), corr

    def _log_gate(self, epoch, g_stats, valid_loss):
        stats = np.asarray(g_stats, dtype=np.float64)
        gm, gs, gc = stats[:, 0].mean(), stats[:, 1].mean(), np.nanmean(stats[:, 2]) if np.isfinite(stats[:, 2]).any() else np.nan
        div = self.model.expert_divergence_percent()
        # expert 발산 ~0% 가 계속되면 두 expert가 갈라지지 않은 것 = 사실상 단일 네트워크
        print(f'[gate] g_mean {gm:.3f}  g_std {gs:.3f}  corr(g,p) {gc:.3f}  expert 발산 {div:.2f}%')
        with open(self.gate_log_path, 'a') as f:
            f.write(f'{epoch},{gm:.4f},{gs:.4f},{gc:.4f},{div:.4f},{valid_loss}\n')
