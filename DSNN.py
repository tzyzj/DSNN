

def tanh(x):
    return np.tanh(x)

class Dendritic(nn.Module):
    
    def __init__(self, Z,M, L):
        super().__init__()
        # layer1
        self.fc1 = nn.Linear(Z, 128)
        self.LIF1=neuron.LIFNode(v_threshold=0.1,surrogate_function=surrogate.ATan())
        # layer2
        self.fc2 = nn.Linear(128, 128)
        self.LIF2=neuron.LIFNode(v_threshold=0.1,surrogate_function=surrogate.ATan())
        # layer3
        self.fc3 = nn.Linear(128, M)
        self.LIF3=neuron.LIFNode(v_threshold=0.1,surrogate_function=surrogate.ATan())       
    
    def forward(self, x):

        x = x.view(1, -1)
        x = self.fc1(x)
        x = self.LIF1(x)
        x = self.fc2(x)
        x = self.LIF2(x)
        x = self.fc3(x)
        x = self.LIF3(x)
        return x
######
class soma(nn.Module):
    def __init__(self,w3,Z):
        super(soma, self).__init__()
        self.params = nn.ParameterDict({'w3': nn.Parameter(w3)})
        self.Z=Z
    def forward(self, x):

        x2 = torch.sum(x, 1)   
        x2 = F.normalize(x2, dim=0)
        x2 = x2.reshape(self.Z,1)
        x2 = F.normalize(x2, dim=0)   
        x=x+x2
        x = F.normalize(x2, dim=0)
        return x
######
class Membrane(nn.Module):
    def __init__(self, w2, q2,M,L):
        super(Membrane, self).__init__()
        self.params = nn.ParameterDict({'w2': nn.Parameter(w2)})
        self.params.update({'q2': nn.Parameter(q2)})
        self.M=M
        self.L=L

    def forward(self, x):
        x = torch.mul(self.params['w2'], x) - self.params['q2']
        x = F.normalize(x, dim=0)
        x = F.normalize(x, dim=0)
        x=torch.sum(x,2)
        x = F.normalize(x, dim=0)
        return x

class Synapse(nn.Module):
    
    def __init__(self, w, q, k,Z, M, L):
        super().__init__()
        self.w = nn.Parameter(w)
        self.q = nn.Parameter(q)
        self.k = k
        self.M = M
        self.L = L
        self.Z = Z
        
    def forward(self, x):
        num, _ = self.w.shape
        min_value, max_value = torch.min(x, dim=1)[0], torch.max(x, dim=1)[0]
        x = (x - min_value.unsqueeze(1)) / (max_value.unsqueeze(1) - min_value.unsqueeze(1))
        x = torch.unsqueeze(x, 1)
        x = x.repeat((1, num, 1))
        y = 5 *torch.tanh(torch.mul(x, self.w)) - self.q
        y = y.view(self.Z, 1, self.L)
        return y

class SNN(nn.Module):
    
    def __init__(self, w, q,w2,q2,w3, k,Z, M, L,tau):
        super().__init__()
        self.L = L
        self.layer = nn.Sequential(
            Synapse(w, q, k,Z, M, L),
            Membrane(w2, q2,M,L),
            soma(w3,Z),
            Dendritic(Z,M, L)
        )

    def forward(self, x):

        if x.size() == torch.Size([self.L]):
            x = x.unsqueeze(0)
        y = self.layer[0](x)
        x = self.layer[1](y)
        x = self.layer[2](x)
        x = self.layer[3](x)
        return x    


