# agenticHPO: Agentic AI for Hyperparameter Optimization in AI for Science and Engineering

agenticHPO is an agentic workflow framework for Hyperparameter Optimization (HPO) using Academy (https://github.com/academy-agents/academy) and LangChain (https://www.langchain.com/langchain). It requires to install academy. Recommand to create a conda environment to install academy:
 
``` 
pip install academy-py 
```

This agenticHPO framework requires access to an OpenAI compatible language model API and contains additional dependencies to langchain and langchain-openai:

```
pip install langchain>=1.0
pip install langchain-openai
```

# Folders and Files:
- MKH: This agenticHPO example about tuning mixed-kernel-heterojunction (MKH) transistors is based on the HPO implementation using ytopt from the link https://github.com/ytopt-team/ytopt/tree/main/ytopt-libe/svms/mkh/ytopt-libe.
- KANs: This agenticHPO example about comparison between Mixture Model vs Splines (Expanded Function Set) is based on the HPO implementation using ytopt from the link https://github.com/ytopt-team/ytopt/tree/main/ytopt-libe/hpo4mse. 
- models.txt: a list for the latest LLM models supported by Argonne Argo API.
- hpo.py is the HPO for KANs (See https://github.com/ytopt-team/ytopt/tree/main/agenticHPO/KANs for the details)
- It requires access to an OpenAI compatible language model API.
- It supports OpenAI GPT 6 models, Google Gemini 4 models, and Anthropic Claude 5.5 models via Argonne Argo API (https://argo.anl.gov). Check Argonne Argo API document for latest model support. 
