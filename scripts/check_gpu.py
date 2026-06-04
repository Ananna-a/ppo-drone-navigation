import torch


def main() -> None:
    print("PyTorch 版本:", torch.__version__)
    print("CUDA 是否可用:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU 数量:", torch.cuda.device_count())
        print("当前设备索引:", torch.cuda.current_device())
        print("当前设备名称:", torch.cuda.get_device_name(torch.cuda.current_device()))
    else:
        print("未检测到可用 GPU，训练时将回退到 CPU。")


if __name__ == "__main__":
    main()
