import argparse
import logging
import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from model.NetWork3 import *
from datasets.ZRRMCRDataset import *
from utils.metrics import get_psnr_torch, get_ssim_torch, get_lpips_torch


from PIL import Image
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params / 1e6

def lpips_norm(img, device='cuda'):
	img = img[:, :, :, np.newaxis].transpose((3, 2, 0, 1))
	img = img / (255. / 2.) - 1
	return torch.Tensor(img).to(device)
def calc_lpips(out, target, loss_fn_alex):
	lpips_out = lpips_norm(out)
	lpips_target = lpips_norm(target)
	LPIPS = loss_fn_alex(lpips_out, lpips_target)
	return LPIPS.detach().cpu().item()

def test(args):

    # Select the requested GPU when CUDA is available.
    device = torch.device("cuda:%d" % args.gpu if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # Create separate folders for logs and rendered images.
    logs_folder =  os.path.join(args.result_dir, 'logs')
    images_folder =  os.path.join(args.result_dir, 'images')
    
    if not os.path.exists(logs_folder):
        os.makedirs(logs_folder)
    if not os.path.exists(images_folder):
        os.makedirs(images_folder)
    
    
    logging.basicConfig(filename=os.path.join(logs_folder, 'test.log'), level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')

    # Load only the ZRR evaluation split.
    test_dataset = AllWeatherDataset(
        args.data_dir,
        patch_size=256,
        filelist=args.test_list_file,
        train=False,
        dataset_name='ZRR'
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    
    # Restore the trained model, accepting checkpoints saved by DDP.
    model = MGCC().to(device)


    if args.data_parallel and torch.cuda.device_count() > 1:

        num_available_gpus = torch.cuda.device_count()
        if num_available_gpus >= 4:
            use_devices = [0, 1, 2, 3]
        else:

            use_devices = list(range(num_available_gpus))
            print(f"可用GPU数量不足4张，将使用{num_available_gpus}张GPU")
        
        print(f"Let's use {len(use_devices)} GPUs: {use_devices}!")

        model = nn.DataParallel(model, device_ids=use_devices)
        model.to(device)
    model.to(device)
    state_dict = torch.load(args.model, map_location=device)

    new_state_dict = {}
    for k, v in state_dict.items():

        key = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[key] = v

    load_target = model.module if isinstance(model, nn.DataParallel) else model
    load_target.load_state_dict(new_state_dict)
    total_params = count_parameters(model)
    print(f'Total trainable parameters: {total_params}')
    model.eval()
    print(load_target.init.w_r, load_target.init.w_g, load_target.init.w_b)
   

    total_batches = len(test_loader)
    print(total_batches)

    psnr_list = []
    ssim_list = []
    lpips_list = []


    # Evaluate image quality without tracking gradients.
    with torch.no_grad(): 

        agvtime=0
        count =0
        for i, databatch in tqdm(enumerate(test_loader), total=total_batches):
            etime = time.time()


            input_raw = databatch['input_raw'].to(device, non_blocking=True)
            gt_rgb = databatch['gt_rgb'].to(device, non_blocking=True)
            input_path = databatch['index'][0]

            signal_time = time.time()
            pred_rgb,_,_ = model(input_raw)
            agvtime=agvtime+(time.time()-signal_time)
            count+=1

            pred_rgb = torch.clamp(pred_rgb, 0, 1)
            gt_rgb = torch.clamp(gt_rgb, 0, 1)
            lpips = get_lpips_torch(pred_rgb, gt_rgb)

            preds = torch.clip(pred_rgb * 255.0, 0, 255.0)
            gt_rgb = torch.clip(gt_rgb * 255.0, 0, 255.0)
            
            single_psnr = get_psnr_torch(preds, gt_rgb)
            single_ssim = get_ssim_torch(preds, gt_rgb)


            psnr_list.append(single_psnr.mean().item())
            ssim_list.append(single_ssim.mean().item())
            lpips_list.append(lpips.item())
            logging.info(f"PSNR: {single_psnr.mean().item()},SSIM: {single_ssim.mean().item()},LPIPS: {lpips.item()},SIGTime: {signal_time - etime},Time: {time.time() - etime}")

            pred_rgb =  preds.round()
            gt_rgb = gt_rgb.round()


            pred_rgb = pred_rgb.squeeze(0).cpu().numpy().astype(np.uint8)
            save_path = os.path.join(images_folder, os.path.basename(input_path)) + '.png'
            Image.fromarray(pred_rgb.transpose(1, 2, 0)).save(save_path)
            
            gt_rgb = gt_rgb.squeeze(0).cpu().numpy().astype(np.uint8)
            save_path = os.path.join(images_folder, os.path.basename(input_path)) + '_gt.png'
            Image.fromarray(gt_rgb.transpose(1, 2, 0)).save(save_path)
        
            
        # Report averages over the complete evaluation set.
        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        avg_lpips = np.mean(lpips_list) 
        print(f"Average PSNR: {avg_psnr:.4f}")
        print(f"Average SSIM: {avg_ssim:.4f}")
        print(f"Average LPIPS: {avg_lpips:.4f}")
        print(f"Average time per image: {agvtime/count:.4f}s")
        logging.info(f"Average PSNR: {avg_psnr},Average SSIM: {avg_ssim},Average LPIPS: {avg_lpips},Average time :{agvtime/count}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="evaluating model")
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--test_list_file', type=str, required=True)

    parser.add_argument('--result_dir', type=str, default='test_outputs/ZRR')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=1, help='multi-threads for data loading')
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--data_parallel', action='store_true')
    args = parser.parse_args()

    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

    test(args)
