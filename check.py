import torch
print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU 设备数量: {torch.cuda.device_count()}")
    print(f"当前GPU设备: {torch.cuda.current_device()}")
    print(f"GPU设备名称: {torch.cuda.get_device_name(0)}")
else:
    print("\n=== CUDA不可用原因排查 ===")
    print("1. 检查PyTorch是否为CUDA版本")
    print("   根据你的配置重新安装PyTorch (选择CUDA版本)")
    print("\n2. 检查显卡驱动")
    print("   - 打开命令行，输入 `nvidia-smi`")
    print("   - 如果显示'不是内部命令'，请安装NVIDIA驱动")
    print("   - 确保驱动支持你安装的PyTorch CUDA版本")
    print("\n3. 检查硬件")
    print("   - 确保你的电脑有NVIDIA独立显卡")
    print("   - 某些笔记本电脑需要在BIOS中启用独显")