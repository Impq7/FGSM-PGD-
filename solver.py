"""solver.py"""
from pathlib import Path

import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
from torchvision.utils import save_image

from models.toynet import ToyNet
from datasets.datasets import return_data
from utils.utils import rm_dir, cuda, where
from adversary import Attack


class Solver(object):
    def __init__(self, args):
        self.args = args

        # Basic
        self.cuda = (args.cuda and torch.cuda.is_available())
        self.epoch = args.epoch
        self.batch_size = args.batch_size
        self.eps = args.eps
        self.lr = args.lr
        self.y_dim = args.y_dim
        self.target = args.target
        self.dataset = args.dataset
        self.data_loader = return_data(args)
        self.global_epoch = 0
        self.global_iter = 0
        self.print_ = not args.silent

        self.env_name = args.env_name
        self.tensorboard = args.tensorboard
        self.visdom = args.visdom
        self.device = torch.device('cuda' if args.cuda else 'cpu')

        self.ckpt_dir = Path(args.ckpt_dir).joinpath(args.env_name)
        if not self.ckpt_dir.exists():
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir = Path(args.output_dir).joinpath(args.env_name)
        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True, exist_ok=True)

        # Visualization Tools
        self.visualization_init(args)

        # Histories
        self.history = dict()
        self.history['acc'] = 0.
        self.history['epoch'] = 0
        self.history['iter'] = 0

        # Models & Optimizers
        self.model_init(args)
        self.load_ckpt = args.load_ckpt
        if self.load_ckpt != '':
            self.load_checkpoint(self.load_ckpt)

        # Adversarial Perturbation Generator
        #criterion = cuda(torch.nn.CrossEntropyLoss(), self.cuda)
        criterion = F.cross_entropy
        self.attack = Attack(self.net, criterion=criterion)

    def visualization_init(self, args):
        # Visdom
        if self.visdom:
            from utils.visdom_utils import VisFunc
            self.port = args.visdom_port
            self.vf = VisFunc(enval=self.env_name, port=self.port)

        # TensorboardX
        if self.tensorboard:
            from tensorboardX import SummaryWriter
            self.summary_dir = Path(args.summary_dir).joinpath(args.env_name)
            if not self.summary_dir.exists():
                self.summary_dir.mkdir(parents=True, exist_ok=True)

            self.tf = SummaryWriter(log_dir=str(self.summary_dir))
            self.tf.add_text(tag='argument', text_string=str(args), global_step=self.global_epoch)

    def model_init(self, args):
        # Network
        self.net = cuda(ToyNet(y_dim=self.y_dim), self.cuda)
        self.net.weight_init(_type='kaiming')

        # Optimizers
        self.optim = optim.Adam([{'params':self.net.parameters(), 'lr':self.lr}],
                                betas=(0.5, 0.999))

    def train(self):
        self.set_mode('train')
        for e in range(self.epoch):
            self.global_epoch += 1

            correct = 0.
            cost = 0.
            total = 0.
            for batch_idx, (images, labels) in enumerate(self.data_loader['train']):
                self.global_iter += 1

                x = Variable(cuda(images, self.cuda))
                y = Variable(cuda(labels, self.cuda))

                logit = self.net(x)
                prediction = logit.max(1)[1]

                correct = torch.eq(prediction, y).float().mean().item()
                cost = F.cross_entropy(logit, y)

                self.optim.zero_grad()
                cost.backward()
                self.optim.step()

                if batch_idx % 100 == 0:
                    if self.print_:
                        print()
                        print(self.env_name)
                        print('[{:03d}:{:03d}]'.format(self.global_epoch, batch_idx))
                        print('acc:{:.3f} loss:{:.3f}'.format(correct, cost.item()))


                    if self.tensorboard:
                        self.tf.add_scalars(main_tag='performance/acc',
                                            tag_scalar_dict={'train':correct},
                                            global_step=self.global_iter)
                        self.tf.add_scalars(main_tag='performance/error',
                                            tag_scalar_dict={'train':1-correct},
                                            global_step=self.global_iter)
                        self.tf.add_scalars(main_tag='performance/cost',
                                            tag_scalar_dict={'train':cost.item()},
                                            global_step=self.global_iter)


            self.test()


        if self.tensorboard:
            self.tf.add_scalars(main_tag='performance/best/acc',
                                tag_scalar_dict={'test':self.history['acc']},
                                global_step=self.history['iter'])
        print(" [*] Training Finished!")

    def test(self):
        self.set_mode('eval')

        correct = 0.
        cost = 0.
        total = 0.

        data_loader = self.data_loader['test']
        for batch_idx, (images, labels) in enumerate(data_loader):
            x = Variable(cuda(images, self.cuda))
            y = Variable(cuda(labels, self.cuda))

            logit = self.net(x)
            prediction = logit.max(1)[1]

            correct += torch.eq(prediction, y).float().sum().item()
            cost += F.cross_entropy(logit, y, size_average=False).item()
            total += x.size(0)

        accuracy = correct / total
        cost /= total


        if self.print_:
            print()
            print('[{:03d}]\nTEST RESULT'.format(self.global_epoch))
            print('ACC:{:.4f}'.format(accuracy))
            print('*TOP* ACC:{:.4f} at e:{:03d}'.format(accuracy, self.global_epoch,))
            print()

            if self.tensorboard:
                self.tf.add_scalars(main_tag='performance/acc',
                                    tag_scalar_dict={'test':accuracy},
                                    global_step=self.global_iter)

                self.tf.add_scalars(main_tag='performance/error',
                                    tag_scalar_dict={'test':(1-accuracy)},
                                    global_step=self.global_iter)

                self.tf.add_scalars(main_tag='performance/cost',
                                    tag_scalar_dict={'test':cost},
                                    global_step=self.global_iter)

        if self.history['acc'] < accuracy:
            self.history['acc'] = accuracy
            self.history['epoch'] = self.global_epoch
            self.history['iter'] = self.global_iter
            self.save_checkpoint('best_acc.tar')

        self.set_mode('train')

    def generate(self, num_sample=100, target=-1, epsilon=0.03, alpha=2/255, iteration=1, attack_type='FGSM'):  # 新增attack_type参数
        self.set_mode('eval')

        x_true, y_true = self.sample_data(num_sample)
        if isinstance(target, int) and (target in range(self.y_dim)):
            y_target = torch.LongTensor(y_true.size()).fill_(target)
        else:
            y_target = None

        # 根据攻击类型选择对应的方法
        if attack_type == 'FGSM':
            x_adv, changed, values = self.FGSM(x_true, y_true, y_target, epsilon, alpha, iteration)
        elif attack_type == 'PGD':
            x_adv, changed, values = self.PGD(x_true, y_true, y_target, epsilon, alpha,iteration)
        else:
            raise ValueError(f"Unsupported attack type: {attack_type}, only FGSM/PGD are allowed")
        
        accuracy, cost, accuracy_adv, cost_adv = values

        # 保存图片时加入攻击类型标识
        save_image(x_true,
                self.output_dir.joinpath(f'legitimate_{attack_type}_t{target}_e{epsilon}_i{iteration}.jpg'),
                nrow=10,
                padding=2,
                pad_value=0.5)
        save_image(x_adv,
                self.output_dir.joinpath(f'perturbed_{attack_type}_t{target}_e{epsilon}_i{iteration}.jpg'),
                nrow=10,
                padding=2,
                pad_value=0.5)
        save_image(changed,
                self.output_dir.joinpath(f'changed_{attack_type}_t{target}_e{epsilon}_i{iteration}.jpg'),
                nrow=10,
                padding=3,
                pad_value=0.5)
        
        from PIL import Image
        import numpy as np

        # 读取3张图（加入攻击类型标识）
        path1 = self.output_dir.joinpath(f'legitimate_{attack_type}_t{target}_e{epsilon}_i{iteration}.jpg')
        path2 = self.output_dir.joinpath(f'changed_{attack_type}_t{target}_e{epsilon}_i{iteration}.jpg')
        path3 = self.output_dir.joinpath(f'perturbed_{attack_type}_t{target}_e{epsilon}_i{iteration}.jpg')

        img1 = Image.open(path1)
        img2 = Image.open(path2)
        img3 = Image.open(path3)

        # 拼接成 左(原图) - 中(扰动) - 右(对抗样本)
        total_width = img1.width + img2.width + img3.width
        max_height = img1.height

        merge_img = Image.new('RGB', (total_width, max_height))
        merge_img.paste(img1, (0, 0))
        merge_img.paste(img2, (img1.width, 0))
        merge_img.paste(img3, (img1.width + img2.width, 0))

        # 保存最终对比图（加入攻击类型标识）
        merge_path = self.output_dir.joinpath(f'comparison_{attack_type}_e{epsilon}_i{iteration}.jpg')
        merge_img.save(merge_path)

        print(f"[*] {attack_type}对比图已保存：{merge_path}")

        if self.visdom:
            self.vf.imshow_multi(x_true.cpu(), title='legitimate', factor=1.5)
            self.vf.imshow_multi(x_adv.cpu(), title=f'perturbed_{attack_type}_e{epsilon},i{iteration})', factor=1.5)
            self.vf.imshow_multi(changed.cpu(), title='changed(white)'.format(epsilon), factor=1.5)

        print(f'[{attack_type} BEFORE] accuracy : {accuracy:.2f} cost : {cost:.3f}')
        print(f'[{attack_type} AFTER] accuracy : {accuracy_adv:.2f} cost : {cost_adv:.3f}')

        self.set_mode('train')


    def sample_data(self, num_sample=100):

        total = len(self.data_loader['test'].dataset)
        seed = torch.FloatTensor(num_sample).uniform_(1, total).long()

        x = self.data_loader['test'].dataset.test_data[seed]
        x = self.scale(x.float().unsqueeze(1).div(255))
        y = self.data_loader['test'].dataset.test_labels[seed]

        return x, y


    def FGSM(self, x, y_true, y_target=None, eps=0.03, alpha=2/255, iteration=1):
        self.set_mode('eval')

        x = Variable(cuda(x, self.cuda), requires_grad=True)
        y_true = Variable(cuda(y_true, self.cuda), requires_grad=False)
        if y_target is not None:
            targeted = True
            y_target = Variable(cuda(y_target, self.cuda), requires_grad=False)
        else:
            targeted = False


        h = self.net(x)
        prediction = h.max(1)[1]
        accuracy = torch.eq(prediction, y_true).float().mean()
        cost = F.cross_entropy(h, y_true)

        if iteration == 1:
            if targeted:
                x_adv, h_adv, h = self.attack.fgsm(x, y_target, True, eps)
            else:
                x_adv, h_adv, h = self.attack.fgsm(x, y_true, False, eps)
        else:
            if targeted:
                x_adv, h_adv, h = self.attack.i_fgsm(x, y_target, True, eps, alpha, iteration)
            else:
                x_adv, h_adv, h = self.attack.i_fgsm(x, y_true, False, eps, alpha, iteration)

        prediction_adv = h_adv.max(1)[1]
        accuracy_adv = torch.eq(prediction_adv, y_true).float().mean()
        cost_adv = F.cross_entropy(h_adv, y_true)

        # make indication of perturbed images that changed predictions of the classifier
        if targeted:
            changed = torch.eq(y_target, prediction_adv)
        else:
            changed = torch.eq(prediction, prediction_adv)
            changed = torch.eq(changed, 0)
        changed = changed.float().view(-1, 1, 1, 1).repeat(1, 3, 28, 28)

        changed[:, 0, :, :] = where(changed[:, 0, :, :] == 1, 252, 91)
        changed[:, 1, :, :] = where(changed[:, 1, :, :] == 1, 39, 252)
        changed[:, 2, :, :] = where(changed[:, 2, :, :] == 1, 25, 25)
        changed = self.scale(changed/255)
        changed[:, :, 3:-2, 3:-2] = x_adv.repeat(1, 3, 1, 1)[:, :, 3:-2, 3:-2]

        self.set_mode('train')

        return x_adv.data, changed.data,\
                (accuracy.item(), cost.item(), accuracy_adv.item(), cost_adv.item())
    
    def PGD(self, x, y_true, y_target=None, eps=0.03, alpha=2/255, num_iter=15):
        self.set_mode('eval')
        device = next(self.net.parameters()).device
        x = x.to(device)
        y_true = y_true.to(device)
        ori_images = x.data.clone().to(device)
        
        if y_target is not None:
            targeted = True
            y_target = Variable(cuda(y_target, self.cuda), requires_grad=False)
        else:
            targeted = False

        # PGD迭代攻击
        for i in range(num_iter):
            x.requires_grad = True
            outputs = self.net(x)
            
            # 计算损失（定向/非定向攻击损失处理）
            if targeted:
                loss = -F.cross_entropy(outputs, y_target)  # 定向攻击：最小化目标类损失
            else:
                loss = F.cross_entropy(outputs, y_true)     # 非定向攻击：最大化原始类损失
            
            self.net.zero_grad()
            loss.backward()

            # 梯度符号更新
            adv_images = x + alpha * x.grad.sign()
            
            # 限制扰动范围在[-eps, eps]
            eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
            # 应用扰动并确保图像像素在合理范围
            x = (ori_images + eta).detach_()
            x = Variable(cuda(x, self.cuda), requires_grad=True)

        # 计算攻击前后的指标
        h = self.net(ori_images)
        prediction = h.max(1)[1]
        accuracy = torch.eq(prediction, y_true).float().mean()
        cost = F.cross_entropy(h, y_true)

        h_adv = self.net(x)
        prediction_adv = h_adv.max(1)[1]
        accuracy_adv = torch.eq(prediction_adv, y_true).float().mean()
        cost_adv = F.cross_entropy(h_adv, y_true)

        # 生成变化标记图
        if targeted:
            changed = torch.eq(y_target, prediction_adv)
        else:
            changed = torch.eq(prediction, prediction_adv)
            changed = torch.eq(changed, 0)
        changed = changed.float().view(-1, 1, 1, 1).repeat(1, 3, 28, 28)

        changed[:, 0, :, :] = where(changed[:, 0, :, :] == 1, 252, 91)
        changed[:, 1, :, :] = where(changed[:, 1, :, :] == 1, 39, 252)
        changed[:, 2, :, :] = where(changed[:, 2, :, :] == 1, 25, 25)
        changed = self.scale(changed/255)
        changed[:, :, 3:-2, 3:-2] = x.repeat(1, 3, 1, 1)[:, :, 3:-2, 3:-2]

        self.set_mode('train')
        return x.data, changed.data, (accuracy.item(), cost.item(), accuracy_adv.item(), cost_adv.item())

        # # ===================== 【新增】对抗训练函数 =====================
    def adv_train(self):
        self.set_mode('train')
        print("\n[*] 开始标准对抗训练 (Clean + PGD Adversarial Samples)\n")
        print(f"PGD params: epsilon={self.args.epsilon}, alpha={self.args.alpha}, iter={self.args.iteration}\n")

        for e in range(self.epoch):
            self.global_epoch += 1
            total_correct = 0
            total_loss = 0.0
            total_samples = 0

            for batch_idx, (images, labels) in enumerate(self.data_loader['train']):
                self.global_iter += 1

                # ===================== 1. 数据预处理 =====================
                images = self.scale(images)                    # → [-1, 1]
                x_clean = Variable(cuda(images, self.cuda), requires_grad=True)
                y = Variable(cuda(labels, self.cuda))

                # ===================== 2. 生成 PGD 对抗样本 =====================
                x_adv = x_clean.detach().clone()
                ori_x = x_clean.detach().clone()
                eps = self.args.epsilon
                alpha = self.args.alpha
                num_iter = self.args.iteration

                for _ in range(num_iter):
                    x_adv.requires_grad_(True)
                    logit_adv = self.net(x_adv)
                    loss_adv = F.cross_entropy(logit_adv, y)
                    
                    self.net.zero_grad()
                    loss_adv.backward()

                    # PGD 更新
                    adv_update = x_adv + alpha * x_adv.grad.sign()
                    eta = torch.clamp(adv_update - ori_x, min=-eps, max=eps)
                    x_adv = torch.clamp(ori_x + eta, min=-1.0, max=1.0).detach()

                # ===================== 3. 联合训练 (Clean + Adv) =====================
                x_combined = torch.cat([x_clean.detach(), x_adv], dim=0)
                y_combined = torch.cat([y, y], dim=0)

                self.net.zero_grad()   # 确保干净
                logit = self.net(x_combined)
                loss = F.cross_entropy(logit, y_combined)

                loss.backward()
                self.optim.step()

                # ===================== 4. 统计指标 =====================
                with torch.no_grad():
                    pred = logit.max(1)[1]
                    correct = torch.eq(pred, y_combined).sum().item()
                    batch_size = x_combined.size(0)

                    total_correct += correct
                    total_loss += loss.item() * batch_size
                    total_samples += batch_size

                # ===================== 5. 打印 =====================
                if batch_idx % 100 == 0:
                    avg_acc = total_correct / total_samples
                    avg_loss = total_loss / total_samples
                    if self.print_:
                        print(f"[{self.global_epoch:03d}:{batch_idx:03d}] "
                              f"acc:{avg_acc:.4f} loss:{avg_loss:.4f} "
                              f"(batch_size={self.batch_size})")

                    if self.tensorboard:
                        self.tf.add_scalars('performance/acc', {'train': avg_acc}, self.global_iter)
                        self.tf.add_scalars('performance/error', {'train': 1 - avg_acc}, self.global_iter)
                        self.tf.add_scalars('performance/cost', {'train': avg_loss}, self.global_iter)

            # 每 epoch 结束后在干净测试集上评估
            self.test()

        print("\n[*] 对抗训练 Finished!")

    def save_checkpoint(self, filename='ckpt.tar'):
        model_states = {
            'net':self.net.state_dict(),
            }
        optim_states = {
            'optim':self.optim.state_dict(),
            }
        states = {
            'iter':self.global_iter,
            'epoch':self.global_epoch,
            'history':self.history,
            'args':self.args,
            'model_states':model_states,
            'optim_states':optim_states,
            }

        file_path = self.ckpt_dir / filename
        torch.save(states, file_path.open('wb+'))
        print("=> saved checkpoint '{}' (iter {})".format(file_path, self.global_iter))

    def load_checkpoint(self, filename='best_acc.tar'):
        file_path = self.ckpt_dir / filename
        if file_path.is_file():
            print("=> loading checkpoint '{}'".format(file_path))
            checkpoint = torch.load(file_path.open('rb'), weights_only=False)
            self.global_epoch = checkpoint['epoch']
            self.global_iter = checkpoint['iter']
            self.history = checkpoint['history']

            self.net.load_state_dict(checkpoint['model_states']['net'])
            self.optim.load_state_dict(checkpoint['optim_states']['optim'])

            print("=> loaded checkpoint '{} (iter {})'".format(file_path, self.global_iter))

        else:
            print("=> no checkpoint found at '{}'".format(file_path))

    def set_mode(self, mode='train'):
        if mode == 'train':
            self.net.train()
        elif mode == 'eval':
            self.net.eval()
        else: raise('mode error. It should be either train or eval')

    def scale(self, image):
        return image.mul(2).add(-1)

    def unscale(self, image):
        return image.add(1).mul(0.5)

    def summary_flush(self, silent=True):
        rm_dir(self.summary_dir, silent)

    def checkpoint_flush(self, silent=True):
        rm_dir(self.ckpt_dir, silent)
