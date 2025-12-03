# OneRel Mac M芯片适配修改记录

本文档记录了对原始OneRel项目所做的所有修改，以支持Mac M系列芯片（M1/M2/M3）。

## 修改的文件列表

### 1. train.py
- 添加了设备自动检测逻辑，优先使用MPS（Apple Silicon GPU）
- 将主要代码封装到main()函数中
- 添加了`if __name__ == '__main__':`保护块，解决多进程启动问题
- 添加了调试打印语句，便于跟踪训练过程

### 2. test.py
- 添加了设备自动检测逻辑，优先使用MPS
- 将主要代码封装到main()函数中
- 添加了`if __name__ == '__main__':`保护块，解决多进程启动问题

### 3. framework/framework.py
- 添加了设备自动检测逻辑，优先使用MPS
- 修改了数据加载器的num_workers参数，MPS设备使用0，避免多进程问题
- 修复了格式化字符串错误（recall的格式化字符串缺少精度说明符）
- 添加了MPS内存清理代码

### 4. utils/tokenize.py
- 将HBTokenizer类的encode方法从单参数(text)改为双参数(first=None, second=None)
- 添加了参数检查和返回segment_ids（全0）
- 更新了文档字符串，说明与原始keras_bert.Tokenizer接口兼容

### 5. data_loader.py
- 无直接修改，但通过framework.py中的num_workers设置解决了多进程问题

### 6. requirements.txt
- 更新了PyTorch版本，支持MPS设备
- 替换keras_bert为transformers库
- 更新了其他依赖包版本

## 保留的未追踪文件

以下文件是Git未追踪但代码运行所必需的：
1. `pre_trained_bert/models--bert-base-cased/` - 预训练的BERT模型

## 删除的文件

以下文件是Git未追踪且不影响代码运行的，已被删除：
1. `.venv/` - Python虚拟环境（可通过requirements.txt重建）
2. `.idea/` - IDE配置文件
3. `__pycache__/` - Python字节码缓存
4. `config/__pycache__/` - 配置模块字节码缓存
5. `framework/__pycache__/` - 框架模块字节码缓存
6. `log/NYT/LOG_OneRel_DATASET_NYT_LR_1e-05_BS_6Max_len100Bert_ML200DP_0.2EDP_0.1` - 训练日志文件
7. `models/__pycache__/` - 模型模块字节码缓存
8. `pre_trained_bert/.locks/` - 模型锁文件
9. `utils/__pycache__/` - 工具模块字节码缓存

## 主要解决的问题

1. **多进程启动问题**：通过添加`if __name__ == '__main__':`保护块和设置MPS设备的num_workers=0解决
2. **tokenizer兼容性问题**：修改encode方法以支持first参数
3. **内存管理问题**：添加MPS内存清理代码
4. **设备兼容性问题**：添加MPS设备支持，同时保持与CUDA和CPU的兼容性

## 使用方法

### 环境设置
1. 创建虚拟环境：
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # 或
   .venv\Scripts\activate  # Windows
   ```

2. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

### 训练模型
```bash
python train.py --dataset NYT --batch_size 6
```

### 测试模型
```bash
python test.py --dataset NYT --model_name your_model_name
```

## 注意事项

1. Mac M芯片的内存有限，建议使用较小的批处理大小（如4-8）
2. 如果遇到内存不足错误，可以进一步减小批处理大小
3. 确保使用的是ARM64原生版本的Python和依赖，避免使用Rosetta转译