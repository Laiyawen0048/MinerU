# Copyright (c) Opendatalab. All rights reserved.
import copy
import json
import os
import sys
import shutil
import csv
from pathlib import Path
from loguru import logger

# ============== 全局路径强制设置 ==============
# 设置基础路径
BASE_PATH = r"D:/pyuser/PycharmProjects/pythonProject4/venv312/Lib/site-packages"

# 确保基础路径存在
if not os.path.exists(BASE_PATH):
    logger.error(f"基础路径不存在: {BASE_PATH}")
    sys.exit(1)

# 设置所有环境变量使用此路径
os.environ["PYTHONPATH"] = BASE_PATH
sys.path = [BASE_PATH] + [p for p in sys.path if BASE_PATH not in p]

# 设置模型缓存路径
os.environ["MODELSCOPE_CACHE"] = os.path.join(BASE_PATH, "model_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(BASE_PATH, "model_cache")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(BASE_PATH, "model_cache")

# 创建必要的目录
for dir_name in ["model_cache", "temp_pdfs"]:
    dir_path = os.path.join(BASE_PATH, dir_name)
    os.makedirs(dir_path, exist_ok=True)

# 设置FASTTEXT_MODEL_PATH
FASTTEXT_MODEL_PATH = os.path.join(BASE_PATH, "fasttext_model", "lid.176.ftz")
os.environ["FASTTEXT_MODEL_PATH"] = FASTTEXT_MODEL_PATH

# 确保模型文件存在
if not os.path.exists(FASTTEXT_MODEL_PATH):
    # 从库中复制模型文件
    src_path = os.path.join(BASE_PATH, "fast_langdetect", "ft_detect", "resources", "lid.176.ftz")
    if os.path.exists(src_path):
        os.makedirs(os.path.dirname(FASTTEXT_MODEL_PATH), exist_ok=True)
        shutil.copyfile(src_path, FASTTEXT_MODEL_PATH)
        logger.info(f"已复制模型文件到: {FASTTEXT_MODEL_PATH}")
    else:
        logger.error(f"原始模型文件不存在: {src_path}")
        sys.exit(1)

logger.info(f"使用模型路径: {FASTTEXT_MODEL_PATH}")


# 强制重写mineru的语言检测函数
def fixed_detect_lang(text):
    # 对于中文文本直接返回"zh"
    return "zh"


# ============== 主代码部分 ==============
os.environ['MINERU_MODEL_SOURCE'] = "modelscope"
from mineru.cli.common import convert_pdf_bytes_to_bytes_by_pypdfium2, prepare_env, read_fn
from mineru.data.data_reader_writer import FileBasedDataWriter
from mineru.utils.draw_bbox import draw_layout_bbox, draw_span_bbox
from mineru.utils.enum_class import MakeMode
from mineru.backend.vlm.vlm_analyze import doc_analyze as vlm_doc_analyze
from mineru.backend.pipeline.pipeline_analyze import doc_analyze as pipeline_doc_analyze
from mineru.backend.pipeline.pipeline_middle_json_mkcontent import union_make as pipeline_union_make
from mineru.backend.pipeline.model_json_to_middle_json import result_to_middle_json as pipeline_result_to_middle_json
from mineru.backend.vlm.vlm_middle_json_mkcontent import union_make as vlm_union_make
from mineru.utils.models_download_utils import auto_download_and_get_model_root_path

# 应用语言检测函数的修复
import mineru.utils.language

mineru.utils.language.detect_lang = fixed_detect_lang
import mineru.backend.pipeline.para_split

mineru.backend.pipeline.para_split.detect_lang = fixed_detect_lang


def do_parse(
        output_dir,  # Output directory for storing parsing results
        pdf_file_names: list[str],  # List of PDF file names to be parsed
        pdf_bytes_list: list[bytes],  # List of PDF bytes to be parsed
        p_lang_list: list[str],  # List of languages for each PDF, default is 'ch' (Chinese)
        backend="pipeline",  # The backend for parsing PDF, default is 'pipeline'
        parse_method="auto",  # The method for parsing PDF, default is 'auto'
        formula_enable=True,  # Enable formula parsing
        table_enable=True,  # Enable table parsing
        server_url=None,  # Server URL for vlm-sglang-client backend
        f_draw_layout_bbox=True,  # Whether to draw layout bounding boxes
        f_draw_span_bbox=True,  # Whether to draw span bounding boxes
        f_dump_md=True,  # Whether to dump markdown files
        f_dump_middle_json=True,  # Whether to dump middle JSON files
        f_dump_model_output=True,  # Whether to dump model output files
        f_dump_orig_pdf=True,  # Whether to dump original PDF files
        f_dump_content_list=True,  # Whether to dump content list files
        f_make_md_mode=MakeMode.MM_MD,  # The mode for making markdown content
        start_page_id=0,  # Start page ID for parsing
        end_page_id=None,  # End page ID for parsing
):
    if backend == "pipeline":
        # Process PDF bytes
        for idx, pdf_bytes in enumerate(pdf_bytes_list):
            new_pdf_bytes = convert_pdf_bytes_to_bytes_by_pypdfium2(pdf_bytes, start_page_id, end_page_id)
            pdf_bytes_list[idx] = new_pdf_bytes

        # Analyze the PDF document
        infer_results, all_image_lists, all_pdf_docs, lang_list, ocr_enabled_list = pipeline_doc_analyze(
            pdf_bytes_list, p_lang_list, parse_method=parse_method,
            formula_enable=formula_enable, table_enable=table_enable
        )

        for idx, model_list in enumerate(infer_results):
            model_json = copy.deepcopy(model_list)
            pdf_file_name = pdf_file_names[idx]
            local_image_dir, local_md_dir = prepare_env(output_dir, pdf_file_name, parse_method)
            image_writer, md_writer = FileBasedDataWriter(local_image_dir), FileBasedDataWriter(local_md_dir)

            images_list = all_image_lists[idx]
            pdf_doc = all_pdf_docs[idx]
            _lang = lang_list[idx]
            _ocr_enable = ocr_enabled_list[idx]

            middle_json = pipeline_result_to_middle_json(model_list, images_list, pdf_doc, image_writer, _lang,
                                                         _ocr_enable, formula_enable)

            # 修复：pdf_info 是一个列表，每个元素代表一页
            pdf_info_list = middle_json["pdf_info"]

            # 准备目录结构 - 按数据类型分类存储
            data_type_dir = os.path.join(local_md_dir, "structured_data")
            text_dir = os.path.join(data_type_dir, "text")
            table_dir = os.path.join(data_type_dir, "tables")
            image_dir = os.path.join(data_type_dir, "images")
            os.makedirs(text_dir, exist_ok=True)
            os.makedirs(table_dir, exist_ok=True)
            os.makedirs(image_dir, exist_ok=True)

            # 收集所有元素
            all_elements = []
            for page_info in pdf_info_list:
                all_elements.extend(page_info.get("elements", []))

            # === 提取并保存不同类型的数据 ===
            # 提取文本数据
            text_items = [item for item in all_elements if item.get("type") == "text"]
            all_text_content = []
            for text_idx, text_item in enumerate(text_items, 1):
                content = text_item.get("content", "")
                if content:
                    # 保存单个文本段落
                    with open(os.path.join(text_dir, f"paragraph_{text_idx}.txt"), "w", encoding="utf-8") as f:
                        f.write(content)
                    all_text_content.append(content)

            # 保存合并后的文本数据
            if all_text_content:
                with open(os.path.join(text_dir, "full_text.txt"), "w", encoding="utf-8") as f:
                    f.write("\n\n".join(all_text_content))

            # 提取表格数据并保存为CSV格式
            table_items = [item for item in all_elements
                           if item.get("type") == "table" and "cells" in item]
            for table_idx, table_item in enumerate(table_items, 1):
                # 构建CSV数据
                # 找出最大行列索引
                max_row_idx = max(cell["row_idx"] for row in table_item["cells"] for cell in row)
                max_col_idx = max(cell["col_idx"] for row in table_item["cells"] for cell in row)

                # 创建二维数组存放表格数据
                table_data = [["" for _ in range(max_col_idx + 1)] for _ in range(max_row_idx + 1)]

                # 填充表格数据
                for row in table_item["cells"]:
                    for cell in row:
                        row_idx = cell["row_idx"]
                        col_idx = cell["col_idx"]
                        content = cell.get("content", "")

                        # 处理包含行跨度和列跨度的单元格
                        row_span = cell.get("row_span", 1)
                        col_span = cell.get("col_span", 1)

                        # 将内容放入主单元格
                        table_data[row_idx][col_idx] = content

                        # 如果有行跨度或列跨度，填充其他单元格
                        for i in range(row_idx, row_idx + row_span):
                            for j in range(col_idx, col_idx + col_span):
                                if i != row_idx or j != col_idx:
                                    # 标记跨行跨列单元格为空
                                    table_data[i][j] = ""

                # 保存为CSV文件
                csv_filename = os.path.join(table_dir, f"table_{table_idx}.csv")
                with open(csv_filename, 'w', encoding='utf-8', newline='') as csvfile:
                    csv_writer = csv.writer(csvfile)
                    for row in table_data:
                        csv_writer.writerow(row)

                # 保存表格元数据
                metadata = {
                    "page": table_item.get("page_idx", 0),
                    "position": table_item.get("bbox", {}),
                    "row_count": len(table_data),
                    "column_count": len(table_data[0]) if table_data else 0,
                    "source": f"table_{table_idx}.csv"
                }
                with open(os.path.join(table_dir, f"table_{table_idx}_metadata.json"), "w", encoding="utf-8") as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=4)

            # 提取图像数据
            image_items = [item for item in all_elements
                           if item.get("type") == "image"]
            for img_idx, img_item in enumerate(image_items, 1):
                image_file_name = img_item.get("image_path", "")
                if image_file_name:
                    image_path = os.path.join(local_image_dir, image_file_name)
                    if os.path.exists(image_path):
                        # 获取文件扩展名
                        _, file_extension = os.path.splitext(image_path)
                        # 构建新的文件名
                        new_filename = f"image_{img_idx}{file_extension.lower()}"
                        # 复制图像文件
                        shutil.copy2(image_path, os.path.join(image_dir, new_filename))

                        # 保存图像元数据
                        metadata = {
                            "original_name": os.path.basename(image_file_name),
                            "page": img_item.get("page_idx", 0),
                            "position": img_item.get("bbox", {}),
                            "description": img_item.get("alt_text", ""),
                            "file_name": new_filename
                        }
                        with open(os.path.join(image_dir, f"image_{img_idx}_metadata.json"), "w",
                                  encoding="utf-8") as f:
                            json.dump(metadata, f, ensure_ascii=False, indent=4)
            # === 数据提取结束 ===

            # Draw bounding boxes (optional)
            if f_draw_layout_bbox:
                draw_layout_bbox(pdf_info_list, pdf_bytes, local_md_dir, f"{pdf_file_name}_layout.pdf")
            if f_draw_span_bbox:
                draw_span_bbox(pdf_info_list, pdf_bytes, local_md_dir, f"{pdf_file_name}_span.pdf")

            # Dump original PDF
            if f_dump_orig_pdf:
                md_writer.write(f"{pdf_file_name}_origin.pdf", pdf_bytes)

            # Dump markdown
            if f_dump_md:
                image_dir_name = str(os.path.basename(local_image_dir))
                md_content_str = pipeline_union_make(pdf_info_list, f_make_md_mode, image_dir_name)
                md_writer.write_string(f"{pdf_file_name}.md", md_content_str)

            # Dump content list
            if f_dump_content_list:
                image_dir_name = str(os.path.basename(local_image_dir))
                content_list = pipeline_union_make(pdf_info_list, MakeMode.CONTENT_LIST, image_dir_name)
                md_writer.write_string(f"{pdf_file_name}_content_list.json",
                                       json.dumps(content_list, ensure_ascii=False, indent=4))

            # Dump middle JSON
            if f_dump_middle_json:
                md_writer.write_string(f"{pdf_file_name}_middle.json",
                                       json.dumps(middle_json, ensure_ascii=False, indent=4))

            # Dump model output
            if f_dump_model_output:
                md_writer.write_string(f"{pdf_file_name}_model.json",
                                       json.dumps(model_json, ensure_ascii=False, indent=4))

            logger.info(f"结构化数据保存于: {data_type_dir}")


def parse_doc(
        path_list: list[Path],
        output_dir,
        lang="ch",
        backend="pipeline",
        method="auto",
        server_url=None,
        start_page_id=0,
        end_page_id=None
):
    try:
        file_name_list = []
        pdf_bytes_list = []
        lang_list = []

        # Read PDF files
        for path in path_list:
            file_name = str(Path(path).stem)
            pdf_bytes = read_fn(path)
            file_name_list.append(file_name)
            pdf_bytes_list.append(pdf_bytes)
            lang_list.append(lang)

        # Call do_parse to parse the documents
        do_parse(
            output_dir=output_dir,
            pdf_file_names=file_name_list,
            pdf_bytes_list=pdf_bytes_list,
            p_lang_list=lang_list,
            backend=backend,
            parse_method=method,
            start_page_id=start_page_id,
            end_page_id=end_page_id
        )
    except Exception as e:
        logger.exception(e)


if __name__ == '__main__':
    # 设置输入文件路径
    input_pdf = r"C:\Users\沐阳\Desktop\成都市_2024_前30页.pdf"

    # 创建临时PDF路径
    temp_pdf_dir = os.path.join(BASE_PATH, "temp_pdfs")
    os.makedirs(temp_pdf_dir, exist_ok=True)
    temp_pdf_path = os.path.join(temp_pdf_dir, "temp.pdf")

    # 复制PDF到项目路径
    shutil.copy2(input_pdf, temp_pdf_path)

    # 设置最终输出目录
    FINAL_OUTPUT_DIR = r"/MinerU/mineru_pdf"
    os.makedirs(FINAL_OUTPUT_DIR, exist_ok=True)

    # 创建PDF路径列表
    doc_path_list = [Path(temp_pdf_path)]

    # 调用解析函数
    parse_doc(doc_path_list, FINAL_OUTPUT_DIR, backend="pipeline")

    logger.info(f"处理完成！结果保存在: {FINAL_OUTPUT_DIR}")