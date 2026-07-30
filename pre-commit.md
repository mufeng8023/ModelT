# pre-commit

C / C++ / Python 混合项目代码模板, 内置 `pre-commit` 钩子配置, 自动执行代码检查与格式化。

## 目录

<!-- vscode-markdown-toc -->
<!-- vscode-markdown-toc -->

---

## 1. 概述

本仓库的 `.pre-commit-config.yaml` 配置了以下代码质量工具:

| 类别     | 工具                 | 作用                                                 |
| :------- | :------------------- | :--------------------------------------------------- |
| 通用     | pre-commit-hooks     | 行尾空格 / EOF / YAML / JSON / 合并冲突 / 大文件检查 |
| Python   | Ruff (lint + format) | Python 代码检查与格式化                              |
| C / C++  | clang-format         | C / C++ 代码格式化                                   |
| Markdown | markdown-link-check  | Markdown 文档链接有效性检查                          |

---

## 2. 依赖安装

### 2.1 安装 pre-commit (核心工具)

`pre-commit` 是一个 Python 包, 使用 `pip` 安装:

```bash
pip install pre-commit
```

> 建议在虚拟环境中安装, 或全局安装均可;
> 验证安装: `pre-commit --version`

### 2.2 安装 clang-format

`clang-format` 是 clang 工具链的一部分, 用于格式化 C/C++ 代码:

- **Ubuntu / Debian**:

  ```bash
  sudo apt install clang-format
  ```

- **macOS**:

  ```bash
  brew install clang-format
  ```

- **Windows**: 可在 [LLVM 官方发布页](https://releases.llvm.org/) 下载安装包;
  或通过 `choco install llvm` (Chocolatey) 安装;

验证安装: `clang-format --version`

### 2.3 安装 markdown-link-check

`markdown-link-check` 是一个 Node.js 包, 用于检查 Markdown 文件中的链接是否有效:

```bash
npm install -g markdown-link-check
```

> 需要 Node.js (>= 14.x) 和 npm 环境;
> 验证安装: `markdown-link-check --version`

### 2.4 安装 Ruff (Python 检查与格式化)

Ruff 的 pre-commit 钩子由 `ruff-pre-commit` 仓库管理, **pre-commit 会自动下载并运行**, 一般无需手动安装;

但若需要在命令行独立使用, 可安装:

```bash
pip install ruff
```

> 验证安装: `ruff --version`

---

## 3. 配置流程

### 3.1 将钩子安装到当前 Git 仓库

在项目根目录执行:

```bash
# 安装 pre-commit 钩子 (每次 git clone 后执行一次)
pre-commit install

# (可选) 安装提交信息钩子, 用于检查 commit message 格式
pre-commit install --hook-type commit-msg
```

### 3.2 手动触发全部钩子 (调试 / 验证)

```bash
# 对所有文件执行一次全部检查
pre-commit run --all-files
```

### 3.3 针对单个文件触发

```bash
pre-commit run --files path/to/file.py
```

---

## 4. 日常使用

### 4.1 正常提交

安装钩子后, 每次执行 `git commit` 时, pre-commit 会自动对**暂存区**中的文件运行配置的钩子:

- 所有检查通过 -> 自动提交;
- 检查失败 (如格式化问题) -> 钩子可能会自动修复文件, 修复后需重新 `git add` 并再次提交;

### 4.2 跳过钩子 (紧急情况, 不推荐)

```bash
git commit --no-verify -m "your message"
```

### 4.3 更新钩子版本

将所有钩子更新到最新 tag:

```bash
pre-commit autoupdate
```

更新特定仓库的钩子版本:

```bash
pre-commit autoupdate --repo https://github.com/astral-sh/ruff-pre-commit
```

### 4.4 卸载钩子

```bash
pre-commit uninstall
```

---

## 5. 钩子详解

### 5.1 通用检查 (pre-commit-hooks)

| 钩子 ID                   | 作用                                                     |
| :------------------------ | :------------------------------------------------------- |
| `trailing-whitespace`     | 自动去除行尾多余空格                                     |
| `end-of-file-fixer`       | 确保文件末尾有且仅有一个换行符                           |
| `check-yaml`              | 校验 YAML 文件语法 (允许单文件多文档)                    |
| `check-json`              | 校验 JSON 文件语法                                       |
| `check-merge-conflict`    | 检测并阻止合并冲突标记 (`<<<<<<<`, `=======`, `>>>>>>>`) |
| `check-added-large-files` | 检测大于 1024 KB 的文件, 防止误提交大文件                |

### 5.2 Python 代码质量 (Ruff)

使用 `ruff.toml` 作为配置文件, 基于 Google Python Style Guide:

| 钩子 ID       | 作用                               |
| :------------ | :--------------------------------- |
| `ruff`        | 代码 lint 检查, 自动修复可修复项   |
| `ruff-format` | 代码格式化 (替代 Black / autopep8) |

> 配置参考: [`ruff.toml`](./ruff.toml)

### 5.3 C / C++ 格式化 (clang-format)

| 钩子 ID        | 作用                                      |
| :------------- | :---------------------------------------- |
| `clang-format` | 格式化 `.c` / `.cpp` / `.h` / `.hpp` 文件 |

> 配置参考: [`.clang-format`](./.clang-format) (基于 Google C++ Style, 适配 C++17)

### 5.4 Markdown 链接检查 (markdown-link-check)

| 钩子 ID (名称)                       | 触发方式 | 作用                                                  |
| :----------------------------------- | :------- | :---------------------------------------------------- |
| `markdown-link-check` (相对路径检查) | 自动     | 仅检查 Markdown 中的相对路径链接, 忽略外部 https 链接 |
| `markdown-link-check` (全量检查)     | 手动     | 检查所有链接 (包括外部链接)                           |

手动触发全量检查:

```bash
pre-commit run "markdown-link-check" --all-files --hook-stage manual
```

> 配置参考: [`.link-check-relative.json`](./.link-check-relative.json) / [`.link-check.json`](./.link-check.json)

---

## 6. 排除规则

`.pre-commit-config.yaml` 中通过 `exclude` 配置了全局排除路径, 以下目录/文件不会被任何钩子检查:

- `build/`, `dist/`, `.venv/`, `venv/`, `node_modules/`, `__pycache__/`, `.git/`
- IDE 目录: `.vscode/`, `.idea/`
- 缓存目录: `.mypy_cache/`, `.pytest_cache/`, `.ruff_cache/`
- 二进制 / 模型文件: `.pb`, `.onnx`, `.bin`, `.pt`, `.pth`, `.ckpt`, `.h5`, `.hdf5`, `.tflite`, `.onnx` 等;

---

## 7. 常见问题

### Q: 提示 `pre-commit: command not found`

A: 未安装 pre-commit, 请执行 `pip install pre-commit`;

### Q: 提示 `clang-format: command not found`

A: clang-format 未安装或不在 PATH 中, 请参考 [2.2 安装 clang-format](#22-安装-clang-format);

### Q: 提示 `markdown-link-check: command not found`

A: markdown-link-check 未安装, 请执行 `npm install -g markdown-link-check`;

### Q: 如何让 Ruff 跳过某些行或文件?

A: 在代码行尾添加 `# noqa` 跳过单行检查;
在文件头部添加 `# ruff: noqa` 跳过整个文件的检查;
也可在 `ruff.toml` 的 `exclude` 中添加路径;

---

## 8. 相关文件

| 文件                        | 用途                                    |
| :-------------------------- | :-------------------------------------- |
| `.pre-commit-config.yaml`   | pre-commit 钩子配置文件                 |
| `ruff.toml`                 | Ruff (lint + format) 配置文件           |
| `.clang-format`             | clang-format 配置文件 (Google C++ 风格) |
| `.link-check-relative.json` | markdown-link-check 相对链接检查配置    |
| `.link-check.json`          | markdown-link-check 全量链接检查配置    |
| `pylint`                    | Pylint 配置文件 (备用)                  |
