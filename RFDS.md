# **Rectified Flow Distillation Sampling (RFDS)**

**RFDS uses a pretrained, frozen flow-matching model to optimize an image or another differentiable representation**, instead of training the model itself.

We use $t=0$ for pure noise and $t=1$ for clean data.

## **1. Flow Matching**

Given a clean image $x$ and Gaussian noise $\epsilon\sim\mathcal N(0,I)$, define the linear interpolation:

$$
\boxed{x_t=(1-t)\epsilon+tx}
$$

The target velocity is

$$
u_t=\frac{dx_t}{dt}=x-\epsilon.
$$

A flow model $v_\phi$ learns to predict this velocity by minimizing

$$
\boxed{ \mathcal L_{\mathrm{FM}}(\phi) = \mathbb E_{x,\epsilon,t} \left[\|v_\phi(x_t,t,c)-(x-\epsilon)\|^2\right]. }
$$

Here, $c$ represents the text condition.

## **2. Derivation of RFDS**

In flow matching, we optimize the network parameters $\phi$. In RFDS, we **freeze the pretrained network** and instead optimize parameters $\theta$ that generate an image:

$$
x=g(\theta).
$$

### **Step 1: Define the velocity residual**

Using the current generated image, construct

$$
x_t=(1-t)\epsilon+tg(\theta).
$$

The target velocity is $u_t=g(\theta)-\epsilon$, while the pretrained model predicts $v_\phi(x_t,t,c)$.

Define the residual as

$$
\boxed{ r_\phi=v_\phi(x_t,t,c)-(x-\epsilon). }
$$

### **Step 2: Construct a candidate objective**

We can measure the squared velocity discrepancy:

$$
\mathcal J(\theta) = \mathbb E_{t,\epsilon} \left[ \frac12\|r_\phi\|^2 \right].
$$

Unlike ordinary flow matching, the network is fixed and the objective depends on $\theta$ through $x=g(\theta)$.

### **Step 3: Differentiate with respect to** $\theta$

By the chain rule,

$$
\nabla_\theta\mathcal J = \mathbb E\left[ r_\phi \frac{\partial r_\phi}{\partial x}\frac{\partial x}{\partial\theta}\right].
$$

Since

$$
\frac{\partial x_t}{\partial x}=tI,
$$

we obtain

$$
\frac{\partial r_\phi}{\partial x} = \frac{\partial v_\phi}{\partial x_t}\frac{\partial x_t}{\partial x}-\frac{\partial (x-\epsilon)}{\partial x}= t\frac{\partial v_\phi}{\partial x_t}-I.
$$

Therefore, the gradient is

$$
\boxed{ \nabla_\theta\mathcal J = \mathbb E \left[ r_\phi \left(t\frac{\partial v_\phi}{\partial x_t}-I\right)\frac{\partial x}{\partial\theta} \right]. }
$$

### **Step 4: Apply the RFDS approximation**

RFDS uses a surrogate gradient that discards the rectified
flow network Jacobian $\frac{\partial v_\phi}{\partial x_t}$ by setting it to the identity matrix, so

$$
\boxed{ \nabla_\theta\mathcal L_{\mathrm{RFDS}} \approx \mathbb E_{t,\epsilon} \left[ (t-1) \underbrace{r_\phi}_{\text{Flow residual}} \frac{\partial x}{\partial\theta} \right]. }
$$

This is **not the exact gradient of the squared velocity loss**, but a surrogate gradient designed to use the pretrained model as a generative prior.

## **3. Optimization using RFDS**
The RFDS Algorithm.
---

1. Initialize the learnable parameter $\theta$
2. **while** Not Converge **do**
   - Sample random timestep $t$
   - Sample random noise $\epsilon$
   - Optimize $\theta$ based on RFDS

---


## References

https://github.com/yangxiaofeng/rectified_flow_prior
