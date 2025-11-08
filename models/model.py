import os

import utils
import numpy as np
from functools import partial
from models.vit import VisionTransformer
from models.xbert import BertConfig, BertModel
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from timm.models.layers import DropPath

from cvxopt import matrix
from cvxopt.solvers import qp
from cvxopt import solvers
solvers.options['show_progress'] = False

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class IACA(nn.Module):
    def __init__(self, embed_dim, num_head, hidden_dim, mlp_dim, dropout):
        super(IACA, self).__init__()

        self.num_head = num_head
        self.hidden_dim = hidden_dim
        self.head_size = int(self.hidden_dim / self.num_head)

        self.query = nn.Linear(embed_dim, hidden_dim)
        self.key = nn.Linear(embed_dim, hidden_dim)
        self.value = nn.Linear(embed_dim, hidden_dim)
        
        self.attn_proj = nn.Linear(hidden_dim, embed_dim)
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        self.mlp = Mlp(embed_dim, mlp_dim, embed_dim)
        self.mlp_norm = nn.LayerNorm(embed_dim)
        self.softmax = nn.Softmax(dim=-1)
        
        self.drop_path = DropPath(dropout)

    def attention(self, image, text, comet):
        """
        image: B, N, D
        text: B, Lt, D
        comet: B, Lc, D
        """
        B, N, C = text.shape
        q = self.query(text).reshape(B, -1, self.num_head, self.head_size).permute(0, 2, 1, 3)
        q_comet = self.query(comet).reshape(B, -1, self.num_head, self.head_size).permute(0, 2, 1, 3)
        k = self.key(image).reshape(B, -1, self.num_head, self.head_size).permute(0, 2, 1, 3)
        v = self.value(image).reshape(B, -1, self.num_head, self.head_size).permute(0, 2, 1, 3)

        attn_score1 = torch.matmul(q_comet, k.transpose(-1,-2))
        attn_score1 = attn_score1 / math.sqrt(self.head_size)
        attn_prob1 = self.softmax(attn_score1)
        attn_prob1 = self.attn_drop(attn_prob1)
        v_comet = torch.matmul(attn_prob1, v)

        attn_score = torch.matmul(q, q_comet.transpose(-1, -2))
        attn_score = attn_score / math.sqrt(self.head_size)
        attn_prob = self.softmax(attn_score)
        attn_prob = self.attn_drop(attn_prob)
        
        attn_out = torch.matmul(attn_prob, v_comet)
        attn_out = attn_out.permute(0,2,1,3)
        attn_out = attn_out.reshape(B, N, self.hidden_dim)
        
        attn_out = self.attn_proj(attn_out)
        attn_out = self.proj_drop(attn_out)

        return attn_out

    def forward(self, image, text, comet):

        x = text + self.drop_path(self.attention(self.attn_norm(image), self.attn_norm(text), self.attn_norm(comet)))
        x = x + self.drop_path(self.mlp(self.mlp_norm(x)))

        return x# [:, 0, :]

class ALBEF(nn.Module):
    def __init__(self,
                 text_encoder = None,
                 config = None,
                 ):
        super().__init__()
        embed_dim = config['embed_dim']
        vision_width = config['vision_width']
        ssl_mlp_dim = config['ssl_mlp_dim']
        ssl_emb_dim = config['ssl_emb_dim']

        self.visual_encoder = VisionTransformer(
            img_size=config['image_res'], patch_size=16, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        


        bert_config = BertConfig.from_json_file(config['bert_config'])
        self.text_encoder = BertModel.from_pretrained(text_encoder, config=bert_config, add_pooling_layer=False)

        text_width = self.text_encoder.config.hidden_size
        self.visual_intent = nn.Linear(vision_width, embed_dim)
        self.text_intent = nn.Linear(text_width, embed_dim)

        self.linear1 = nn.Linear(embed_dim, vision_width)
        self.linear2 = nn.Linear(embed_dim, vision_width)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)


        self.linear1_t = nn.Linear(embed_dim, text_width)
        self.linear2_t = nn.Linear(embed_dim, text_width)
        self.dropout1_t = nn.Dropout(p=0.1)
        self.dropout2_t = nn.Dropout(p=0.1)

        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)

        self.temp = nn.Parameter(torch.ones([]) * config['temp'])
        self.itm_head = nn.Linear(text_width, 2)
        self.emo_proj = nn.Linear(vision_width, 768)
        self.emo_embedding = nn.Embedding(7, 768)
        self.emo_embedding.weight.data.uniform_(0.1, 0.1)
        self.IACA = IACA(embed_dim=768, num_head=8, hidden_dim=768, mlp_dim=768*4, dropout=0.1)

        self.loss_fn = nn.CrossEntropyLoss()

        self.emo_linear_comet = nn.Linear(text_width, 7, bias=False)  
        self.gatew = nn.Linear(text_width * 2, 1)
        self.alpha = nn.Parameter(torch.ones([]) * 0.5)  
        self.beta = nn.Parameter(torch.ones([]) * 0.5)  
    def forward(self, image, aug1, aug2, text, comet, idx, emo_feat=None, text_pos=None, text_neg=None, ):
        #### image-text alignment ####
        image = rearrange(image, 'b k c h w -> (b k) c h w')
        image_embeds = self.visual_encoder(image)
        pos_image_embeds = rearrange(image_embeds, '(b k) p c -> b k p c', k=10)[:, 0]
        neg_image_embeds = rearrange(image_embeds, '(b k) p c -> b k p c', k=10)[:, 1:]
        neg_image_embeds = rearrange(neg_image_embeds, 'b k p c -> (b k) p c')
        # image_atts = torch.ones(image_embeds.size()[:-1],dtype=torch.long).to(image.device)
        # pos_image_atts = torch.ones(pos_image_embeds.size()[:-1],dtype=torch.long).to(image.device)
        # image_embeds[:,0,:]
        

        image_feat = F.normalize(self.vision_proj(image_embeds[:,0,:]),dim=-1)

        image_feat1 = F.normalize(self.linear1(self.dropout1(image_feat)),dim=-1)
        image_feat2 = F.normalize(self.linear2(self.dropout2(image_feat)),dim=-1)

        emo_i1 = self.emo_proj(image_feat1)
        emo_i2 = self.emo_proj(image_feat2)
        loss_emo_ssl_i = (F.kl_div(F.log_softmax(emo_i1 , dim=1), F.softmax(emo_i2), reduction='batchmean') + \
                        F.kl_div(F.log_softmax(emo_i2 , dim=1), F.softmax(emo_i1), reduction='batchmean')) / 2

        int_i1 = self.visual_intent(image_feat1)
        int_i2 = self.visual_intent(image_feat2)
        loss_int_ssl_i = (F.kl_div(F.log_softmax(int_i1 , dim=1), F.softmax(int_i2), reduction='batchmean') + \
                        F.kl_div(F.log_softmax(int_i2 , dim=1), F.softmax(int_i1), reduction='batchmean')) / 2


        # sim_t2i_targets = F.one_hot(idx, num_classes=10).to(image.device)
        sim_i2i_targets = torch.eye(image_feat1.shape[0]).to(image.device)
        sim_i2i = image_feat1 @ image_feat2.t() / self.temp  # [bs, bs]


        loss_i2i = -torch.sum(F.log_softmax(sim_i2i, dim=1)*sim_i2i_targets ,dim=1).mean()
        loss_i2it = -torch.sum(F.log_softmax(sim_i2i.t(), dim=1)*sim_i2i_targets ,dim=1).mean()
        loss_i2i = (loss_i2i+loss_i2it)/2


        image_feat = rearrange(image_feat, '(b k) c-> b k c', k=10)
        pos_image_feat = image_feat[:, 0, :]  # get the grount truth image
        text_output = self.text_encoder(text.input_ids, attention_mask = text.attention_mask,
                                        return_dict = True, mode = 'text')
        text_embeds = text_output.last_hidden_state  # [bs, seq, 768]
        text_feat = F.normalize(self.text_proj(text_embeds[:,0,:]),dim=-1)  # [bs, 256]

        text_feat1 = F.normalize(self.linear1_t(self.dropout1_t(text_feat)),dim=-1)
        text_feat2 = F.normalize(self.linear2_t(self.dropout2_t(text_feat)),dim=-1)

        emo_t1 = self.emo_linear_comet(text_feat1)
        emo_t2 = self.emo_linear_comet(text_feat2)
        loss_emo_ssl_t = (F.kl_div(F.log_softmax(emo_t1 , dim=1), F.softmax(emo_t2), reduction='batchmean') + \
                        F.kl_div(F.log_softmax(emo_t2 , dim=1), F.softmax(emo_t1), reduction='batchmean')) / 2

        int_t1 = self.text_intent(text_feat1)
        int_t2 = self.text_intent(text_feat2)
        loss_int_ssl_t = (F.kl_div(F.log_softmax(int_t1 , dim=1), F.softmax(int_t2), reduction='batchmean') + \
                        F.kl_div(F.log_softmax(int_t2 , dim=1), F.softmax(int_t1), reduction='batchmean')) / 2

        loss_emo_ssl = (loss_emo_ssl_i + loss_emo_ssl_t) / 2
        loss_int_ssl = (loss_int_ssl_i + loss_int_ssl_t) / 2

        sim_t2t_targets = torch.eye(text_feat1.shape[0]).to(image.device)
        sim_t2t = text_feat1 @ text_feat2.t() / self.temp  # [bs, bs]


        loss_t2t = -torch.sum(F.log_softmax(sim_t2t, dim=1)*sim_t2t_targets ,dim=1).mean()
        loss_t2tt = -torch.sum(F.log_softmax(sim_t2t.t(), dim=1)*sim_t2t_targets ,dim=1).mean()
        loss_t2t = (loss_t2t+loss_t2tt)/2


        sim_t2i_targets = F.one_hot(idx, num_classes=10).to(image.device)
        sim_i2t_targets = torch.eye(pos_image_feat.shape[0]).to(image.device)

        sim_i2t = pos_image_feat @ text_feat.t() / self.temp  # [bs, bs]
        sim_t2i = text_feat.unsqueeze(1) @ image_feat.permute(0, 2, 1) / self.temp  # [bs, 10]
        sim_t2i = sim_t2i.squeeze(1)

        loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1)*sim_i2t_targets,dim=1).mean()
        loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1)*sim_t2i_targets,dim=1).mean()

        loss_ita = (loss_i2t+loss_t2i)/2
        
        emo_labels = emo_feat.argmax(dim=1)
        emo_feat = torch.argmax(emo_feat, dim=1)  # [bs, 7]
        emo_feat = self.emo_embedding(emo_feat)  # [bs, 7, 768]
        pred_emo = self.emo_proj(image_embeds[:,0,:])
        pred_emo_all = rearrange(pred_emo, '(b k) p  -> b k p', k=10)
        pred_emo_pos = pred_emo_all[:, 0]
        loss_emo = F.kl_div(F.log_softmax(pred_emo_pos, dim=1), F.softmax(emo_feat, dim=-1), reduction='batchmean')
        
        #####comet#####        
        # H_C^enc: [B, L_cog, d]
        emo_text = self.emo_linear_comet(text_embeds[:,0,:])
        loss_text_emo = self.loss_fn(emo_text,emo_labels)


        knowl_outputs = self.text_encoder(rearrange(comet["input_ids"], 'b k p  -> (b k) p'), attention_mask = rearrange(comet["attention_mask"], 'b k p  -> (b k) p'),
                                            return_dict = True, mode = 'text')
        
        self.know_single_bundle = [self.text_encoder(
                input_ids=comet["input_ids"][:, i, :],
                attention_mask=comet["attention_mask"][:, i, :],
                return_dict = True, mode = 'text'
            )["last_hidden_state"] for i in range(4) ]


        
        B, L_ctx, d = text_embeds.shape

        # print(emo_feat)
        
        
        if emo_labels.dim() == 2: emo_labels = emo_labels.squeeze(1)
        
        kno_last_hidden_state = self.add_knowl_pos(knowl_outputs["last_hidden_state"], text_output["last_hidden_state"],
                                                        4, emo_labels, self.emo_linear_comet, self.know_single_bundle)
        # knowl_outputs["last_hidden_state"] = kno_last_hidden_state
   
        # encoder_outputs = (src_outputs, knowl_outputs)

        h_C_expanded=kno_last_hidden_state.view(B,4,kno_last_hidden_state.size(1),kno_last_hidden_state.size(2))
        # print('knowl_outputs["last_hidden_state"',knowl_outputs["last_hidden_state"].shape)
        # print('h_C_expanded',h_C_expanded.shape)
        knowl_emb = rearrange(knowl_outputs["last_hidden_state"], '(b k) p c -> b k p c', k=4)
        comet_embeds = h_C_expanded[:,:,0,:] + knowl_emb[:,:,0,:]

        EI_embeds = torch.cat([comet_embeds, emo_feat.unsqueeze(1)], dim=1)  # [bs, 2, 768]
        output_pos = self.IACA(pos_image_embeds, text_embeds, EI_embeds)

        # comet_embeds_cls = comet_embeds.view(B, -1) # [CLS] token of comet
        image_int = self.visual_intent(image_embeds[:,0,:])
        image_int = rearrange(image_int, '(b k) c-> b k c', k=10)
        pos_image_int = image_int[:, 0, :]
        comet_int = self.text_intent(comet_embeds).sum(dim=1)  # [bs, 4, 768]
        
        int_t2i_targets = F.one_hot(idx, num_classes=10).to(image.device)
        int_i2t_targets = torch.eye(image_int.shape[0]).to(image.device)

        int_i2t = pos_image_int @ comet_int.t() / self.temp  # [bs, bs]
        int_t2i = comet_int.unsqueeze(1) @ image_int.permute(0, 2, 1) / self.temp  # [bs, 10]
        int_t2i = int_t2i.squeeze(1)

        loss_i2t_int = -torch.sum(F.log_softmax(int_i2t, dim=1)*int_i2t_targets,dim=1).mean()
        loss_t2i_int = -torch.sum(F.log_softmax(int_t2i, dim=1)*int_t2i_targets,dim=1).mean()

        loss_int = (loss_i2t_int+loss_t2i_int)/2


        B, L_ctx, d = text_embeds.shape
        output_neg = self.IACA(neg_image_embeds, torch.repeat_interleave(text_embeds, repeats=9, dim=0), torch.repeat_interleave(EI_embeds, repeats=9, dim=0))

        vl_embeddings = torch.cat([output_pos[:,0,:], output_neg[:,0,:]],dim=0)  # [3*bs, 768]
        vl_output = self.itm_head(vl_embeddings)  # [3*bs, 2]


       
        pred_emo = F.normalize(pred_emo, dim=-1)       # [3*B, 768]
        emo_feat = torch.repeat_interleave(emo_feat, repeats=10, dim=0)  # [3*bs, 768]

        emo_feat = F.normalize(emo_feat, dim=-1)       # [3*B, 768]
        emotion_sim = (pred_emo * emo_feat).sum(dim=1) # [3*B]
        emotion_sim = (emotion_sim + 1) / 2            # ∈ [0, 1]

       
        image_int = F.normalize(image_int, dim=-1)
        int_feat = torch.repeat_interleave(comet_int, repeats=10, dim=0)  # [3*bs, 768]
        int_feat = F.normalize(int_feat, dim=-1)
        image_int = rearrange(image_int, 'b k c-> (b k) c', k=10)
        intent_sim = (image_int * int_feat).sum(dim=1)
        intent_sim = (intent_sim + 1) / 2

        EI_score = self.alpha * emotion_sim + (1 - self.alpha) * intent_sim  # [3*B]

        itm_labels = torch.cat([torch.ones(B,dtype=torch.long),torch.zeros(9*B,dtype=torch.long)],
                               dim=0).to(image.device)  # [3*bs]
        vl_prob = F.softmax(vl_output, dim=1)[:, 1]  # shape: [3*B]
        final_prob = self.beta * vl_prob + (1 - self.beta) * EI_score  # [3*B]

        #loss_itm = F.cross_entropy(vl_output, itm_labels)
        loss_itm = F.binary_cross_entropy(final_prob, itm_labels.float() )

        return loss_ita, loss_itm, loss_i2i+loss_t2t, loss_emo+loss_emo_ssl+loss_text_emo, loss_int+loss_int_ssl #, intra_loss_ssl, inter_loss_ssl, acc_ssl, loss_emo

    def add_knowl_pos(self, knowl, src_outputs, num_kno, emo_labels, emo_ln, know_single_bundle):
        """
        knowl.shape=(bsz * num_kno, kno_len, d_model)
        """
        
        bsz_mul_num_kno, kno_len, d_model = knowl.shape
        bsz = bsz_mul_num_kno // num_kno
        # print("emo_labels",emo_labels)

        knowl = knowl.reshape(bsz, num_kno, kno_len, d_model)

        # if emo_ln.weight.requires_grad :
        emo_ln.requires_grad_(True)
        if emo_labels.dim() == 2:
            emo_labels = emo_labels.squeeze(1)
        # print(emo_ln.weight)
        # print(know_single_bundle[0].shape)
        pred_utter = emo_ln(src_outputs[:,0])
        label_ctx_emo = torch.argmax(pred_utter, dim=1)
        # random.shuffle(know_single_bundle)
        # know_single_bundle1 = copy.deepcopy(know_single_bundle) +  copy.deepcopy(know_single_bundle)+  copy.deepcopy(know_single_bundle)+  copy.deepcopy(know_single_bundle)
    
        pred_li = [emo_ln(item[:,0,:].reshape(bsz,d_model) ) for item in know_single_bundle ]
        loss_li = []
        grad_li = []
        for i,item in enumerate(pred_li):
            criterion = nn.CrossEntropyLoss()
            criterion.requires_grad = True
            loss_li.append(criterion(item, emo_labels)) # emo_labels
            loss_li[-1].backward()
            grad_li.append(emo_ln.weight.grad.cpu().detach().numpy())
        grad_out,lambda_ = cal_grad(grad_list=grad_li,cost_list=loss_li,m=5376,size_in=768,size_out=7)
        grad_ = torch.from_numpy(grad_out).type(torch.float32)
        grad_mean = torch.mean(grad_,0).cuda()
        # print("lambda_",grad_.shape,lambda_,grad_mean.shape) # torch.Size([32, 768])

        emo_ln.zero_grad() # clear the grad trunk

        # emo_logits = emo_ln(knowl[:,0,0,:].reshape(bsz,d_model) )
        # print(type(emo_logits),type(emo_labels))
        utter = knowl[:, :, 0, :].unsqueeze(-2).expand(bsz, num_kno, kno_len, d_model)
        knowl = torch.add(knowl, grad_mean[ None,None,None,:])

        # emo_loss = nn.CrossEntropyLoss()(emo_logits, emo_labels)

        # print("loss_li",loss_li)
        coef = self.gatew(torch.cat([knowl, utter], dim=-1)).sigmoid()
        # print(knowl.shape,utter.shape, coef.shape) #torch.Size([10, 5, 38, 768]) torch.Size([10, 5, 38, 768])
        # (bsz, num_kno, kno_len, d_model)
        knowl = coef * knowl + (1 - coef) * utter # knowl + grad_mean
        # print(knowl.shape)
        # knowl_for_rnn = knowl.reshape(bsz, num_kno * kno_len, d_model)
        # out, _ = self.lstm(knowl_for_rnn)
        knowl = knowl.reshape(bsz * num_kno, kno_len, d_model)
        return knowl
    
    def add_knowl_pos_infer(self, knowl, src_outputs, num_kno, emo_labels, emo_ln, know_single_bundle):

        bsz_mul_num_kno, kno_len, d_model = knowl.shape
        bsz = bsz_mul_num_kno // num_kno

        knowl = knowl.reshape(bsz, num_kno, kno_len, d_model)

        with torch.set_grad_enabled(True):
            # emo_ln_copy = copy.deepcopy(emo_ln)
            # know_single_bundle = self.know_single_bundle
            # print(id(emo_ln_copy),id(emo_ln))
            emo_ln.requires_grad_(True)
            if emo_labels.dim() == 2:
                emo_labels = emo_labels.squeeze(1)
            # print("emo_labels",emo_labels.shape)
            # print(know_single_bundle[0].shape)

            # utter = knowl[:, :, 0, :].unsqueeze(-2).expand(bsz, num_kno, kno_len, d_model)
            # print("src_outputs.shape",src_outputs.shape)
            # fsadfasf
            pred_utter = emo_ln(src_outputs[:,0])
            label_ctx_emo = torch.argmax(pred_utter, dim=1)
            # print("pred_utter",label_ctx_emo)
            # print("emo_label", emo_labels)

            pred_li = [emo_ln(item[:,0,:].reshape(bsz,d_model) ) for item in know_single_bundle ]
            # print(pred_li[-1])
            loss_li = []
            grad_li = []

            for i,item in enumerate(pred_li):
                criterion = nn.CrossEntropyLoss()
                criterion.requires_grad = True
                loss_li.append(criterion(item, emo_labels))
                loss_li[-1].backward()
                grad_li.append(emo_ln.weight.grad.cpu().detach().numpy())
            # print(pred_li[-1],loss_li[-1])
            grad_out,lambda_ = cal_grad(grad_list=grad_li,cost_list=loss_li,m=5376,size_in=768,size_out=7)
            grad_ = torch.from_numpy(grad_out).type(torch.float32)
            # ()
            grad_mean = torch.mean(grad_,0).cuda()
            # print("lambda_",grad_.shape,lambda_,grad_mean.shape) # torch.Size([32, 768])
            emo_ln.zero_grad() # clear the grad trunk

            # emo_logits = emo_ln(knowl[:,0,0,:].reshape(bsz,d_model) )
            # print(type(emo_logits),type(emo_labels))
            utter = knowl[:, :, 0, :].unsqueeze(-2).expand(bsz, num_kno, kno_len, d_model)
            knowl = torch.add(knowl, grad_mean[ None,None,None,:]) # knowl + grad_mean

        coef = self.gatew(torch.cat([knowl, utter], dim=-1)).sigmoid()
        # print(knowl.shape,utter.shape, coef.shape) #torch.Size([10, 5, 38, 768]) torch.Size([10, 5, 38, 768])
        # (bsz, num_kno, kno_len, d_model)
        knowl = coef * knowl + (1 - coef) * utter # knowl + grad_mean
        # print(knowl.shape)
        # knowl_for_rnn = knowl.reshape(bsz, num_kno * kno_len, d_model)
        # out, _ = self.lstm(knowl_for_rnn)
        knowl = knowl.reshape(bsz * num_kno, kno_len, d_model)
        return knowl

    def _build_mlp(self, in_dim, mlp_dim, out_dim):
        if not utils.is_dist_avail_and_initialized():
            return nn.Sequential(OrderedDict([
                ("layer1", nn.Linear(in_dim, mlp_dim)),
                ("bn1", nn.BatchNorm1d(mlp_dim)),
                ("relu1", nn.ReLU(inplace=True)),
                # ("layer2", nn.Linear(mlp_dim, mlp_dim)),
                # ("bn2", nn.BatchNorm1d(mlp_dim)),
                # ("relu2", nn.ReLU(inplace=True)),
                ("layer3", nn.Linear(mlp_dim, out_dim)),
            ]))
        else:
            return nn.Sequential(OrderedDict([
                ("layer1", nn.Linear(in_dim, mlp_dim)),
                ("bn1", nn.SyncBatchNorm(mlp_dim)),
                ("relu1", nn.ReLU(inplace=True)),
                # ("layer2", nn.Linear(mlp_dim, mlp_dim)),
                # ("bn2", nn.SyncBatchNorm(mlp_dim)),
                # ("relu2", nn.ReLU(inplace=True)),
                ("layer3", nn.Linear(mlp_dim, out_dim)),
            ]))
def get_Gh(grad_list,cost_list_,m):
    cost_list = [cost_list_[i].cpu().detach().numpy() for i in range(len(cost_list_)) ]
#     print(cost_list)
    N = len(cost_list)
    G = np.zeros([N,m])
    b = []

    for i in range(N):
#         print(grad_list[i][0])
        g = grad_list[i].flatten()
        G[i][:] = g
#         G[i][-1] = -1.0
        b.append(float(cost_list[i])) # add cost

    b = np.array(b)
#     print(b)
    GG = matrix(G)
    hh = matrix(b)
    # print(GG)
    return GG,hh

def cal_grad(grad_list, cost_list,m,size_in,size_out):

    N = len(cost_list)

    GG,hh = get_Gh(grad_list,cost_list,m)
    P = matrix(GG)*matrix(GG).T

    q = -matrix(hh)
    # print(P,q)
    G = matrix(-np.eye(N))
    h = matrix(np.zeros(N))
    A = matrix(np.ones([1,N]))
    b = matrix(np.ones([1]))

#     print(0)
    res = qp(P,q,G=G,h=h,A=A,b=b)
    # print(1)
    d = -np.array(GG).T.dot(np.array(res['x']))[:,0].reshape(size_out,size_in)

    return d,np.array(res['x'])

@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
        for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


class Intra_SIMCLRLOSS(nn.Module):
    """
    This is the SimCLR loss in https://arxiv.org/abs/2002.05709
    The embedding vectors are assumed to have size (2 x batch_size, embedding_dim) and
    the memory layout that can be reshaped into shape (2, batch_size, embedding_dim).
    This memory layout is consistent with the SimCLR collator in
    https://github.com/facebookresearch/vissl/blob/master/vissl/data/collators/simclr_collator.py
    Config params:
        temperature (float): the temperature to be applied on the logits
    """

    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature
        self.labels = None
        self.masks = None
        self.last_local_batch_size = None

    def forward(self, q_a, q_b):

        q_a = F.normalize(q_a, dim=-1, p=2)
        q_b = F.normalize(q_b, dim=-1, p=2)
        q_a = rearrange(q_a, '(b k) c-> b k c', k=10)
        q_b = rearrange(q_b, '(b k) c-> b k c', k=10)

        local_batch_size = q_a.size(0)
        candidate_size = q_a.size(1)

        # 
        # k_a, k_b = utils.all_gather_batch_with_grad([q_a, q_b])

        if local_batch_size != self.last_local_batch_size:
            self.labels = torch.arange(candidate_size, device=q_a.device)
            total_batch_size = local_batch_size * utils.get_world_size()
            self.masks = F.one_hot(self.labels, candidate_size) * 1e9
            self.labels = repeat(self.labels, 'k -> (b k)', b=local_batch_size)
            self.masks = self.masks.unsqueeze(0)
            self.last_local_batch_size = local_batch_size

        logits_aa = torch.matmul(q_a, q_a.transpose(1, 2)) / self.tau
        logits_aa = logits_aa - self.masks
        logits_bb = torch.matmul(q_b, q_b.transpose(1, 2)) / self.tau
        logits_bb = logits_bb - self.masks
        logits_ab = torch.matmul(q_a, q_b.transpose(1, 2)) / self.tau
        logits_ba = torch.matmul(q_b, q_a.transpose(1, 2)) / self.tau
        logits_aa = rearrange(logits_aa, 'b k c-> (b k) c', k=10)
        logits_bb = rearrange(logits_bb, 'b k c-> (b k) c', k=10)
        logits_ab = rearrange(logits_ab, 'b k c-> (b k) c', k=10)
        logits_ba = rearrange(logits_ba, 'b k c-> (b k) c', k=10)

        loss_a = F.cross_entropy(torch.cat([logits_ab, logits_aa], dim=1), self.labels)
        loss_b = F.cross_entropy(torch.cat([logits_ba, logits_bb], dim=1), self.labels)
        loss = (loss_a + loss_b) / 2  # divide by 2 to average over all samples
        
        return loss


class Inter_SIMCLRLoss(nn.Module):
    """
    This is the SimCLR loss in https://arxiv.org/abs/2002.05709
    The embedding vectors are assumed to have size (2 x batch_size, embedding_dim) and
    the memory layout that can be reshaped into shape (2, batch_size, embedding_dim).
    This memory layout is consistent with the SimCLR collator in
    https://github.com/facebookresearch/vissl/blob/master/vissl/data/collators/simclr_collator.py
    Config params:
        temperature (float): the temperature to be applied on the logits
    """

    def __init__(self, temperature=0.1):
        super().__init__()
        self.tau = temperature
        self.labels = None
        self.masks = None
        self.last_local_batch_size = None

    def forward(self, q_a, q_b):

        q_a = F.normalize(q_a, dim=-1, p=2)
        q_b = F.normalize(q_b, dim=-1, p=2)
        # q_a = rearrange(q_a, '(b k) c-> b k c', k=10)
        # q_b = rearrange(q_b, '(b k) c-> b k c', k=10)

        local_batch_size = q_a.size(0)
        # candidate_size = q_a.size(1)

        
        k_a, k_b = utils.all_gather_batch_with_grad([q_a, q_b])

        if local_batch_size != self.last_local_batch_size:
            #----used for topic ssl----#
            # self.labels = torch.arange(candidate_size, device=q_a.device)
            # self.labels = repeat(self.labels, 'k -> (b k)', b=local_batch_size)
            # self.masks = F.one_hot(self.labels, candidate_size) * 1e9
            # self.masks = self.masks.unsqueeze(0)
            #----used for total ssl----#
            self.labels = local_batch_size * utils.get_rank() + torch.arange(
                local_batch_size, device=q_a.device
            )
            total_batch_size = local_batch_size * utils.get_world_size()
            self.masks = F.one_hot(self.labels, total_batch_size) * 1e9
            self.last_local_batch_size = local_batch_size

        logits_aa = torch.matmul(q_a, k_a.transpose(0, 1)) / self.tau
        logits_aa = logits_aa - self.masks
        logits_bb = torch.matmul(q_b, k_b.transpose(0, 1)) / self.tau
        logits_bb = logits_bb - self.masks
        logits_ab = torch.matmul(q_a, k_b.transpose(0, 1)) / self.tau
        logits_ba = torch.matmul(q_b, k_a.transpose(0, 1)) / self.tau
        #----used for topic ssl----#
        # logits_aa = rearrange(logits_aa, 'b k c-> (b k) c', k=10)
        # logits_bb = rearrange(logits_bb, 'b k c-> (b k) c', k=10)
        # logits_ab = rearrange(logits_ab, 'b k c-> (b k) c', k=10)
        # logits_ba = rearrange(logits_ba, 'b k c-> (b k) c', k=10)

        loss_a = F.cross_entropy(torch.cat([logits_ab, logits_aa], dim=1), self.labels)
        loss_b = F.cross_entropy(torch.cat([logits_ba, logits_bb], dim=1), self.labels)
        loss = (loss_a + loss_b) / 2  # divide by 2 to average over all samples
        
        # compute accuracy
        with torch.no_grad():
            pred = torch.argmax(torch.cat([logits_ab, logits_aa], dim=1), dim=-1)
            correct = pred.eq(self.labels).sum()
            acc = 100 * correct / local_batch_size

        return {'loss': loss, 'acc': acc}

        
if __name__=='__main__':
    import argparse
    from tqdm import tqdm
    import ruamel.yaml as yaml
    from models.tokenization_bert import BertTokenizer
    from dataset import create_dataset, create_sampler, create_loader

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/SRS.yaml')
    parser.add_argument('--output_dir', default='output/SRS')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--text_encoder', default='bert-base-chinese')
    parser.add_argument('--evaluate', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', default=True, type=bool)
    args = parser.parse_args()

    config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)

    train_dataset, val_dataset, test_dataset = create_dataset('srs', config)
    samplers = [None, None, None]
    train_loader, val_loader, test_loader = create_loader([train_dataset, val_dataset, test_dataset],samplers,
                                                          batch_size=[4]+[8]+[8],
                                                          num_workers=[4,4,4],
                                                          is_trains=[True, False, False],
                                                          collate_fns=[None,None,None])
    tokenizer = BertTokenizer.from_pretrained(args.text_encoder)

    model = ALBEF(config=config, text_encoder=args.text_encoder)
    # model = model.cuda()
    max_word = 0
    for (image, aug1, aug2, text, idx) in tqdm(train_loader):
        # image, idx = image.cuda(), idx.cuda()
        # aug1, aug2 = aug1.cuda(), aug2.cuda()
        text = tokenizer(text, max_length=512, padding='longest', truncation=True, return_tensors="pt")
        text = text.to(image.device)
        loss_ita, loss_itm = model(image, aug1, aug2, text, idx)
        break