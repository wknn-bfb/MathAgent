"""
test_mcp.py — Phase 2 MCP 工具验证脚本

直接导入 mcp_server 的函数测试，不走 stdio 协议（更方便调试）。

运行方式：
  cd MathAgent
  python test_mcp.py              # 全部测试
  python test_mcp.py --case 1     # 只跑指定 case
"""

import argparse
import base64
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

# 直接导入工具函数（跳过 MCP 协议层，直接测逻辑）
from mcp_server import python_executor, plot_generator, web_search, cleanup_session

SESSION = "test_session"

PASS_CRITERIA = """
验收标准：
  Case 1 (python_executor 正常执行)：stdout 含计算结果，success=True
  Case 2 (python_executor 错误代码)：stderr 含错误信息，success=False，进程不崩溃
  Case 3 (python_executor 超时)：    stderr 含"超时"，success=False
  Case 4 (python_executor 沙箱拦截)：写 TMP_DIR 以外的路径被 PermissionError 拦截
  Case 5 (python_executor 允许写入)：写入 TMP_DIR 内的文件成功
  Case 6 (plot_generator)：          image_base64 非空且是合法 base64，有 plot_description
  Case 7 (web_search)：              results 非空（需要 TAVILY_API_KEY）
"""


# ── Case 1：正常执行 ────────────────────────────────────────────────────────
def case1_normal_execution():
    print("\n" + "="*60)
    print("Case 1：python_executor 正常执行")
    print("="*60)

    code = """
import numpy as np
data = np.array([1, 2, 3, 4, 5])
print(f"均值：{data.mean()}")
print(f"标准差：{data.std():.4f}")
print(f"最大值：{data.max()}")
"""
    result = python_executor(code, SESSION)
    _print_result(result)

    assert result["success"],         f"❌ success 应为 True，实际：{result}"
    assert "均值" in result["stdout"], f"❌ stdout 应含计算结果"
    assert result["stderr"] == "",     f"❌ stderr 应为空"
    print("  ✓ PASS")
    return result


# ── Case 2：错误代码 ────────────────────────────────────────────────────────
def case2_error_code():
    print("\n" + "="*60)
    print("Case 2：python_executor 错误代码（不应崩溃）")
    print("="*60)

    code = """
x = [1, 2, 3]
print(x[10])  # IndexError
"""
    result = python_executor(code, SESSION)
    _print_result(result)

    assert not result["success"],       "❌ success 应为 False"
    assert "IndexError" in result["stderr"] or "index" in result["stderr"].lower(), \
        f"❌ stderr 应含错误信息，实际：{result['stderr']}"
    print("  ✓ PASS")
    return result


# ── Case 3：超时 ────────────────────────────────────────────────────────────
def case3_timeout():
    print("\n" + "="*60)
    print("Case 3：python_executor 超时控制")
    print("="*60)

    # 临时把超时改为 2 秒，避免真的等 60 秒
    import config
    original = config.EXECUTOR_TIMEOUT
    config.EXECUTOR_TIMEOUT = 2

    code = """
import time
time.sleep(10)   # 故意超时
print("不应该打印这行")
"""
    result = python_executor(code, SESSION)
    config.EXECUTOR_TIMEOUT = original  # 恢复

    _print_result(result)
    assert not result["success"],     "❌ success 应为 False"
    assert "超时" in result["stderr"], f"❌ stderr 应含超时提示，实际：{result['stderr']}"
    print("  ✓ PASS")
    return result


# ── Case 4：沙箱拦截非法写入 ───────────────────────────────────────────────
def case4_sandbox_block():
    print("\n" + "="*60)
    print("Case 4：沙箱拦截 TMP_DIR 以外的写入")
    print("="*60)

    code = """
# 尝试写入项目根目录（应该被拦截）
with open("hack.txt", "w") as f:
    f.write("不应该能写这里")
print("如果看到这行说明拦截失败")
"""
    result = python_executor(code, SESSION)
    _print_result(result)

    assert not result["success"], "❌ success 应为 False（写入应被拦截）"
    assert "PermissionError" in result["stderr"] or "沙箱" in result["stderr"], \
        f"❌ stderr 应含拦截信息，实际：{result['stderr']}"

    # 确认文件没有真的被创建
    hack_file = ROOT / "hack.txt"
    assert not hack_file.exists(), "❌ hack.txt 被创建了，沙箱失效！"
    print("  ✓ PASS")
    return result


# ── Case 5：允许写入受控目录 ───────────────────────────────────────────────
def case5_sandbox_allow():
    print("\n" + "="*60)
    print("Case 5：允许写入 TMP_DIR 内的文件")
    print("="*60)

    code = """
import os
out_path = os.path.join(TMP_DIR, "result.txt")
with open(out_path, "w") as f:
    f.write("计算结果：42")
print(f"已写入：{out_path}")
"""
    result = python_executor(code, SESSION)
    _print_result(result)

    assert result["success"], f"❌ success 应为 True，实际：{result['stderr']}"
    assert "已写入" in result["stdout"], "❌ 写入未成功"

    # 确认文件确实存在
    tmp_file = Path(result["tmp_dir"]) / "result.txt"
    assert tmp_file.exists(), f"❌ 文件未找到：{tmp_file}"
    content = tmp_file.read_text(encoding="utf-8")
    assert "42" in content, f"❌ 文件内容不对：{content}"
    print(f"  文件内容：{content}")
    print("  ✓ PASS")
    return result


# ── Case 6：plot_generator ─────────────────────────────────────────────────
def case6_plot_generator():
    print("\n" + "="*60)
    print("Case 6：plot_generator 生成图表")
    print("="*60)

    code = """
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 4 * np.pi, 200)
y1 = np.sin(x)
y2 = np.exp(-0.2 * x) * np.sin(x)

plt.figure(figsize=(8, 4))
plt.plot(x, y1, label="sin(x)", linewidth=1.5)
plt.plot(x, y2, label="衰减振荡", linewidth=1.5, linestyle="--")
plt.xlabel("x")
plt.ylabel("y")
plt.title("正弦曲线与衰减振荡对比")
plt.legend()
plt.grid(True, alpha=0.3)
"""
    result = plot_generator(code, SESSION)
    _print_result(result, hide_b64=True)

    assert result["success"],              f"❌ success 应为 True，实际：{result['stderr']}"
    assert result["image_base64"],         "❌ image_base64 不应为空"
    assert result["plot_description"],     "❌ plot_description 不应为空"

    # 验证 base64 合法性
    try:
        img_bytes = base64.b64decode(result["image_base64"])
        assert img_bytes[:8] == b"\x89PNG\r\n\x1a\n", "❌ 不是合法的 PNG 文件"
        print(f"  图片大小：{len(img_bytes) / 1024:.1f} KB")
    except Exception as e:
        assert False, f"❌ base64 解码失败：{e}"

    print(f"  plot_description：{result['plot_description']}")
    print("  ✓ PASS")
    return result


# ── Case 7：web_search ─────────────────────────────────────────────────────
def case7_web_search():
    print("\n" + "="*60)
    print("Case 7：web_search（需要 TAVILY_API_KEY）")
    print("="*60)

    import config
    if not config.TAVILY_API_KEY:
        print("  ⚠️  TAVILY_API_KEY 未配置，跳过此 Case")
        print("      在 .env 中添加 TAVILY_API_KEY 后重新运行")
        return None

    result = web_search("CUMCM 2023 数学建模竞赛题目", max_results=2)
    _print_result(result)

    assert result["success"],  f"❌ success 应为 True，实际：{result['error']}"
    assert result["results"],  "❌ results 不应为空"
    assert len(result["results"]) <= 3, "❌ 结果数量超过上限 3 条"

    for r in result["results"]:
        assert r["title"],   "❌ title 不应为空"
        assert r["url"],     "❌ url 不应为空"
        assert r["snippet"], "❌ snippet 不应为空"
        print(f"  • {r['title'][:50]}...")
        print(f"    {r['url']}")

    print("  ✓ PASS")
    return result


# ── 辅助函数 ───────────────────────────────────────────────────────────────
def _print_result(result: dict, hide_b64: bool = False):
    display = dict(result)
    if hide_b64 and "image_base64" in display:
        b64_len = len(display["image_base64"])
        display["image_base64"] = f"<base64 数据，{b64_len} 字符>"
    for k, v in display.items():
        v_str = str(v)
        if len(v_str) > 120:
            v_str = v_str[:120] + "..."
        print(f"  {k}: {v_str}")


# ── 主入口 ─────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Phase 2 MCP 工具验证")
    parser.add_argument("--case", type=int, choices=range(1, 8),
                        help="只运行指定 case（默认全部）")
    args = parser.parse_args()

    print(PASS_CRITERIA)

    cases = {
        1: case1_normal_execution,
        2: case2_error_code,
        3: case3_timeout,
        4: case4_sandbox_block,
        5: case5_sandbox_allow,
        6: case6_plot_generator,
        7: case7_web_search,
    }

    passed = 0
    failed = 0

    targets = {args.case: cases[args.case]} if args.case else cases

    for num, fn in targets.items():
        try:
            fn()
            passed += 1
        except AssertionError as e:
            print(f"  {e}")
            failed += 1
        except Exception as e:
            print(f"  ❌ Case {num} 异常：{e}")
            import traceback
            traceback.print_exc()
            failed += 1

    # 清理测试产生的临时文件
    cleanup_session(SESSION)
    print(f"\n  已清理临时目录 session_{SESSION}")

    print("\n" + "="*60)
    print(f"Phase 2 验证完成：{passed} 通过，{failed} 失败")
    print("="*60)


if __name__ == "__main__":
    main()
