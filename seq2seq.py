

import numpy
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self,vocab_size,emb_dims,hid_size):
        super().__init__()

        self.embedding=nn.Embedding(num_embeddings=vocab_size,embedding_dim=emb_dims)
        self.rnn=nn.GRU(input_size=emb_dims,
                        hidden_size=hid_size,
                        batch_first=True,
                        num_layers=2)
        
    def forward(self,x):
        embedded=self.embedding(x)
        output,final_hidden=self.rnn(embedded)
        return final_hidden



class Decoder(nn.Module):
    def __init__(self,tar_vocab_size,emb_dims,hid_size):
        super().__init__()

        self.decoder_embedding=nn.Embedding(num_embeddings=tar_vocab_size,
                                            embedding_dim=emb_dims)
        self.decoder_rnn=nn.GRU(input_size=emb_dims,
                                hidden_size=hid_size,
                                num_layers=2,
                                batch_first=True)
        self.fc=nn.Linear(in_features=hid_size,out_features=tar_vocab_size)

    def forward(self,x,hidden):
        embedded=self.decoder_embedding(x)
        output,hidden=self.decoder_rnn(embedded,hidden)
        output=output[:,-1,:]
        logits=self.fc(output)
        return logits,hidden
    



class Seq2SeqVanilla(nn.Module):
    def __init__(self,target_vocab_size,vocab_size,emb_dims,hid_size):
        super().__init__()
        self.encoder=Encoder(vocab_size=vocab_size,hid_size=hid_size,emb_dims=emb_dims)
        self.decoder=Decoder(tar_vocab_size=target_vocab_size,hid_size=hid_size,emb_dims=emb_dims)


    def forward(self,src,trg,sos_idx,teacher_forcing_ratio=0.5):



        batch_size = src.size(0)
        trg_len = trg.size(1)
        vocab_size = self.decoder.fc.out_features

    
        outputs = torch.zeros(batch_size, trg_len, vocab_size, device=src.device)

 
        hidden = self.encoder(src)   


        input_token = torch.full(
            (batch_size, 1),
            sos_idx,
            dtype=torch.long,
            device=src.device)
    

        for t in range(trg_len):
            logits, hidden = self.decoder(input_token, hidden)
            outputs[:, t, :] = logits
            next_token = logits.argmax(dim=1, keepdim=True)
            input_token = next_token

        return outputs



batch_size = 4
src_len = 6
max_len = 7

src_vocab_size = 20
tgt_vocab_size = 25

emb_dim = 16
hid_size = 32

sos_idx = 1

# Dummy source sentences
src = torch.randint(
    low=0,
    high=src_vocab_size,
    size=(batch_size, src_len)
)

print("src shape:", src.shape)
print("src dtype:", src.dtype)


model = Seq2SeqVanilla(
    target_vocab_size=tgt_vocab_size,
    vocab_size=src_vocab_size,
    emb_dims=emb_dim,
    hid_size=hid_size,
)
outputs = model(src, sos_idx=sos_idx,trg=max_len)
print("outputs shape:", outputs.shape)
print("outputs dtype:", outputs.dtype)
