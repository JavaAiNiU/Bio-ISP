import os

def process_files(directory_path):
    """Extract the metric value and epoch from checkpoint filenames."""

    files = [f for f in os.listdir(directory_path) if f.endswith('.pth')]


    file_info_list = []


    for file_name in files:

        parts = file_name.split('_')
        if len(parts) >= 3 and parts[-1].endswith('.pth'):
            loss = parts[-2]
            epoch = parts[-1].split('.')[0]


            file_info_list.append({
                '文件名': file_name,
                'Loss': loss,
                'epoch': epoch
            })


    if not file_info_list:
        print("目录中没有符合条件的.pth文件。")

    return file_info_list
