from backend.document_loader import DocumentLoader
from backend.milvus_writer import MilvusWriter
from backend.embedding import EmbeddingService
from backend.milvus_client import MilvusManager
import os

# 初始化组件
loader = DocumentLoader()
embedding_service = EmbeddingService()
milvus_manager = MilvusManager()
milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)

# 文档文件夹
doc_folder = 'data/documents'
all_documents = []

# 遍历所有文档
for filename in os.listdir(doc_folder):
    file_path = os.path.join(doc_folder, filename)
    try:
        # 加载文档并分片
        docs = loader.load_document(file_path, filename)
        all_documents.extend(docs)
        print(f'加载 {filename} 完成，{len(docs)} 个分片')
    except Exception as e:
        print(f'加载 {filename} 失败: {str(e)}')

print(f'总分片数: {len(all_documents)}')

if all_documents:
    print('写入Milvus...')
    milvus_writer.write_documents(all_documents)
    print('所有文档上传成功！')
else:
    print('没有文档需要上传')