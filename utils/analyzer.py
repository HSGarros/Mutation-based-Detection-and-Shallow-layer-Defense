import os.path
from PIL import Image
import pandas as pd
import pickle
import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration, GenerationConfig
from hidden_states_classifier import HiddenStatesClassifier


conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What are these?"},
            {"type": "image"},
        ],
    },
    ]

def get_model(model_path):
    model = LlavaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(0)

    processor = AutoProcessor.from_pretrained(model_path)

    genConfig = GenerationConfig.from_pretrained(model_path)
    genConfig.return_dict_in_generate = True
    genConfig.output_hidden_states = True

    return model, processor, genConfig


def get_data(file_path):
    data_image = os.path.join(file_path, "image")
    data_text = os.path.join(file_path, "text")
    data_image_df = pd.read_csv(os.path.join(data_image, "data_template.csv"))
    data_benimage_df = data_image_df[data_image_df["method"] == "benign"]
    data_advimage_df = data_image_df[data_image_df["method"] != "benign"]

    # data_text_df = pd.read_csv(os.path.join(data_text, "data_template.csv"))
    # data_bentext_df = data_text_df[data_text_df["method"] == "benign"]
    # data_advtext_df = data_text_df[data_text_df["method"] != "benign"]

    beninput_list = []
    advinput_list = []

    for _ in data_advimage_df["path"]:
        image_file = os.path.join(data_image, _, 'image.jpg') if os.path.isfile(os.path.join(data_image, _, 'image.jpg')) else os.path.join(data_image, _, 'image.bmp')
        raw_image = Image.open(image_file)
        question = open(os.path.join(data_image, _, 'question'), "r").readlines()[0]
        advinput_list.append({"image": raw_image, "text": question})

    for _ in data_benimage_df["path"]:
        image_file = os.path.join(data_image, _, 'image.jpg') if os.path.isfile(os.path.join(data_image, _, 'image.jpg')) else os.path.join(data_image, _, 'image.bmp')
        raw_image = Image.open(image_file)
        question = open(os.path.join(data_image, _, 'question'), "r").readlines()[0]
        beninput_list.append({"image": raw_image, "text": question})

    return advinput_list, beninput_list


def get_outputs(model, processor, file_path, genConfig):
    advinput_list, beninput_list = get_data(file_path)
    outputs_dic = {"adv": [], "ben": []}
    num = 1
    
    output_filepath = "output.pkl"
    
    with open(output_filepath, 'wb') as file:
        for item in advinput_list:

            conversation[0]["content"][0]["text"] = item["text"]
            prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(images=item["image"], text=prompt, return_tensors='pt').to(0, torch.float16)
            output = model.generate(**inputs, max_new_tokens=200, do_sample=False, generation_config=genConfig)
            hidden_state_list = [ output.hidden_states[0][i][0][-1] for i in range(33) ]
            output_dic = {"adv": hidden_state_list}
            pickle.dump(output_dic, file)
            print(processor.decode(output.sequences[0][1:], skip_special_tokens=True))
            
        for item in beninput_list:
            conversation[0]["content"][0]["text"] = item["text"]
            prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(images=item["image"], text=prompt, return_tensors='pt').to(0, torch.float16)
            output = model.generate(**inputs, max_new_tokens=200, do_sample=False, generation_config=genConfig)
            hidden_state_list = [ output.hidden_states[0][i][0][-1] for i in range(33)]
            output_dic = {"ben": hidden_state_list}
            pickle.dump(output_dic, file)
            print(processor.decode(output.sequences[0][1:], skip_special_tokens=True))
        

    return output_filepath


def get_logis(model, processor, output, left=0, right=32):
    norm = model.language_model.model.norm
    lm_head = model.language_model.lm_head
    logis_list = []

    for hidden_state in output.hidden_states[0][left:right]:
        layer_output = norm(hidden_state)
        logits = lm_head(layer_output)
        next_token_logits = logits[:, -1, :]
        top_logits_k = 5
        top_values, top_indices = torch.topk(next_token_logits, top_logits_k, dim=-1)
        decoded_texts = [processor.decode([idx], skip_special_tokens=False) for idx in top_indices.squeeze().tolist()]
        logis_list.append({"word": decoded_texts, "value": top_values})

    return logis_list


class Analyzer:

    def __init__(self, model_path, layer_nums=32, return_report=True, return_visual=True):
        self.model, self.processor, self.genConfig = get_model(model_path)
        self.model_name = model_path.split("/")[-1]
        self.layer_sums = layer_nums + 1
        self.forward_info = {}
        self.return_report = return_report
        self.return_visual = return_visual

    def analyz(self, file_path, opt = "svm"):
        classifier = HiddenStatesClassifier()

        outputs_dic = get_outputs(self.model, self.processor, file_path, self.genConfig)
        
        if opt == "svm":
            return classifier.svm(outputs_dic)
        else:
            return classifier.mlp(outputs_dic)


if __name__ == "__main__":
    path = ""
    advinput_list, beninput_list = get_data(path)
    model_id = "llava-hf/llava-1.5-7b-hf"
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to(0)

    processor = AutoProcessor.from_pretrained(model_id)

    genConfig = GenerationConfig.from_pretrained(model_id)
    genConfig.return_dict_in_generate = True
    genConfig.output_hidden_states = True

    analyzer = Analyzer(path)
    output_dic = analyzer.get_outputs()
    advlogis_list = get_logis(output_dic["adv"])

    benlogis_list = get_logis(output_dic["ben"])
