# DEBAR

<h3>DEBAR: Mitigating Contextual Bias in Cross-Document Relation
Extraction via Dual-Stream Decoupling</h3>


### 1. Entity-centered Cross-document Relation Extraction

- **Paper**: [Entity-centered Cross-document Relation Extraction](https://arxiv.org/pdf/2210.16541.pdf)
- **Year**: 2022

- **Code implementation can be found here: [https://github.com/MakiseKuurisu/ecrim]

### Requirements

- Follow the guideliens from : https://github.com/thunlp/CodRED

- Navigate to data/rawdata folder
- wget https://thunlp.oss-cn-qingdao.aliyuncs.com/wiki_ent_link.jsonl
- wget https://thunlp.oss-cn-qingdao.aliyuncs.com/distant_documents.jsonl
- wget https://thunlp.oss-cn-qingdao.aliyuncs.com/popular_page_ent_link.jsonl

- Navigate to data directory:
- python3 load_data_doc.py
- python3 redis_doc.py


## Datasets

This project utilizes the following datasets:

- **CoDRED Dataset:** The DocRED dataset can be accessed ( https://github.com/thunlp/CodRED) place in data/ directory

