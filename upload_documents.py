"""批量上传法律文档到知识库"""
import sys
import os
from pathlib import Path

# 添加项目根目录到路径
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from backend.document_loader import DocumentLoader
from backend.milvus_client import MilvusManager
from backend.milvus_writer import MilvusWriter
from backend.embedding import EmbeddingService
from backend.parent_chunk_store import ParentChunkStore

def main():
    print("=" * 60)
    print("开始批量上传法律文档到知识库")
    print("=" * 60)
    
    # 初始化服务
    print("\n[1/6] 初始化服务...")
    loader = DocumentLoader()
    parent_chunk_store = ParentChunkStore()
    milvus_manager = MilvusManager()
    embedding_service = EmbeddingService()
    milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)
    
    # 初始化Milvus集合
    print("\n[2/6] 初始化Milvus集合...")
    milvus_manager.init_collection()
    
    # 文档目录
    data_dir = BASE_DIR / "data" / "documents"
    if not data_dir.exists():
        print(f"错误：文档目录不存在: {data_dir}")
        return
    
    # 获取所有支持的文件
    supported_files = list(data_dir.glob("*.txt")) + list(data_dir.glob("*.docx")) + list(data_dir.glob("*.pdf"))
    if not supported_files:
        print(f"错误：目录中没有找到支持的文件: {data_dir}")
        return
    
    print(f"\n[3/6] 找到 {len(supported_files)} 个文档:")
    for f in supported_files:
        print(f"  - {f.name}")
    
    # 处理每个文档
    print("\n[4/6] 开始处理文档...")
    total_chunks = 0
    
    for file_path in txt_files:
        filename = file_path.name
        print(f"\n  处理文档: {filename}")
        
        # 删除已有的同名文档
        try:
            delete_expr = f'filename == "{filename}"'
            milvus_manager.delete(delete_expr)
            parent_chunk_store.delete_by_filename(filename)
            print(f"    - 已删除旧数据")
        except Exception as e:
            print(f"    - 删除旧数据时出错（可能不存在）: {e}")
        
        # 加载和分片文档
        try:
            new_docs = loader.load_document(str(file_path), filename)
            if not new_docs:
                print(f"    - 错误：文档处理失败，未能提取内容")
                continue
            
            parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
            leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
            
            print(f"    - 生成父级分块: {len(parent_docs)} 个")
            print(f"    - 生成叶子分块: {len(leaf_docs)} 个")
            
            # 保存到数据库
            parent_chunk_store.upsert_documents(parent_docs)
            milvus_writer.write_documents(leaf_docs)
            
            total_chunks += len(leaf_docs)
            print(f"    - ✓ 成功上传")
            
        except Exception as doc_err:
            print(f"    - ✗ 处理失败: {doc_err}")
    
    print("\n[5/6] 验证上传结果...")
    try:
        results = milvus_manager.query(
            output_fields=["filename", "file_type"],
            limit=10000,
        )
        
        file_stats = {}
        for item in results:
            filename = item.get("filename", "")
            if filename not in file_stats:
                file_stats[filename] = 0
            file_stats[filename] += 1
        
        print(f"\n  知识库中的文档:")
        for filename, count in file_stats.items():
            print(f"  - {filename}: {count} 个分块")
        
    except Exception as e:
        print(f"  查询失败: {e}")
    
    print("\n" + "=" * 60)
    print(f"批量上传完成！")
    print(f"总共处理了 {len(txt_files)} 个文档")
    print(f"总共上传了 {total_chunks} 个叶子分块")
    print("=" * 60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()