import argparse
import logging
import os
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np


from model.NetWork3 import *
from utils.metrics import get_psnr_torch, get_ssim_torch, get_lpips_torch
from PIL import Image


from datasets.MCRDataset import MCRDataset

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params / 1e6

def test(args):

    # Select the requested GPU when CUDA is available.
    device = torch.device("cuda:%d" % args.gpu if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    

    # Create separate folders for logs and rendered images.
    logs_folder = os.path.join(args.result_dir, 'logs')
    images_folder = os.path.join(args.result_dir, 'images')
    
    if not os.path.exists(logs_folder):
        os.makedirs(logs_folder)
    if not os.path.exists(images_folder):
        os.makedirs(images_folder)
    

    logging.basicConfig(filename=os.path.join(logs_folder, 'test.log'), level=logging.INFO, format='%(asctime)s - %(levelname)s: %(message)s')


    # Load the MCR evaluation split without random cropping.
    test_dataset = MCRDataset(
        data_dir=args.data_dir,
        image_list_file=args.test_list_file,
        patch_size=False,
        split='test'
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


    print(f"Loading weights from {args.model}")
    state_dict = torch.load(args.model, map_location=device)
    

    new_state_dict = {}
    for k, v in state_dict.items():
        key = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[key] = v
        

    model.load_state_dict(new_state_dict)


    model.to(device)
    
    total_params = count_parameters(model)
    print(f'Total trainable parameters: {total_params:.2f} M')
    model.eval()
   

    total_batches = len(test_loader)
    print(f"Total test batches: {total_batches}")
    

    psnr_list = []
    ssim_list = []
    lpips_list = []

    # Evaluate image quality without tracking gradients.
    with torch.no_grad(): 
        agvtime = 0
        count = 0
        
        for i, databatch in tqdm(enumerate(test_loader), total=total_batches):
            etime = time.time()
            
            input_raw = databatch['input_raw'].to(device, non_blocking=True)
            gt_rgb = databatch['gt_rgb'].to(device, non_blocking=True)
            

            input_path = databatch.get('index', [f'img_{count:04d}'])[0]

            signal_time = time.time()

            pred_rgb, _, _ = model(input_raw)
            agvtime = agvtime + (time.time() - signal_time)
            count += 1


            pred_rgb_clamped = torch.clamp(pred_rgb, 0, 1)
            gt_rgb_clamped = torch.clamp(gt_rgb, 0, 1)
            lpips = get_lpips_torch(pred_rgb_clamped, gt_rgb_clamped)


            preds_255 = torch.clip(pred_rgb * 255.0, 0, 255.0)
            gt_rgb_255 = torch.clip(gt_rgb * 255.0, 0, 255.0)
            
            single_psnr = get_psnr_torch(preds_255, gt_rgb_255)
            single_ssim = get_ssim_torch(preds_255, gt_rgb_255)

            psnr_list.append(single_psnr.mean().item())
            ssim_list.append(single_ssim.mean().item())
            lpips_list.append(lpips.item())
            
            logging.info(f"Image: {os.path.basename(input_path)} | PSNR: {single_psnr.mean().item():.4f}, SSIM: {single_ssim.mean().item():.4f}, LPIPS: {lpips.item():.4f}, SIGTime: {signal_time - etime:.4f}, Time: {time.time() - etime:.4f}")


        # Report averages over the complete evaluation set.
        avg_psnr = np.mean(psnr_list)
        avg_ssim = np.mean(ssim_list)
        avg_lpips = np.mean(lpips_list) 
        
        print(f"\n====================== Test Results ======================")
        print(f"Average PSNR: {avg_psnr:.4f}")
        print(f"Average SSIM: {avg_ssim:.4f}")
        print(f"Average LPIPS: {avg_lpips:.4f}")
        print(f"Average time per image: {agvtime/count:.4f}s")
        print(f"==========================================================")
        
        logging.info(f"Average PSNR: {avg_psnr:.4f}, Average SSIM: {avg_ssim:.4f}, Average LPIPS: {avg_lpips:.4f}, Average time: {agvtime/count:.4f}s")

if __name__ == '__main__':


    parser = argparse.ArgumentParser(description="evaluating model on MCR dataset")
    parser.add_argument('--gpu', type=int, default=0)
    

    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--test_list_file', type=str, required=True)
    

    parser.add_argument('--result_dir', type=str, default='test_outputs/MCR')
    
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=2, help='multi-threads for data loading')
    

    parser.add_argument('--model', type=str, required=True)
    
    args = parser.parse_args()

    if not os.path.exists(args.result_dir):
        os.makedirs(args.result_dir)

    test(args)
