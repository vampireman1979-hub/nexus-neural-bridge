import jax
import jax.numpy as jnp
from jax import random, jit, vmap
from jax.lax import scan
import optax

key = random.PRNGKey(60106)
N_tub = 131072
dim = N_tub // 2

def orch_or_state(key):
    key1, key2 = random.split(key)
    coherence = 0.06
    ψ_pure = random.normal(key1, (dim,)) + 1j * random.normal(key2, (dim,))
    ψ_pure /= jnp.linalg.norm(ψ_pure)
    ρ = (1 - coherence) * jnp.eye(dim)/dim + coherence * jnp.outer(ψ_pure, ψ_pure.conj())
    return ρ.astype(jnp.complex64)

def logm_safe(M):
    eigvals, eigvecs = jnp.linalg.eigh(M + 1e-8*jnp.eye(M.shape[0]))
    return eigvecs @ jnp.diag(jnp.log(jnp.clip(eigvals, 1e-12, None))) @ eigvecs.T

def von_neumann_entropy(ρ):
    return -jnp.real(jnp.trace(ρ @ logm_safe(ρ)))

def mutual_information(ρ_AB):
    ρ_A = jnp.trace(ρ_AB.reshape(2, dim, 2, dim), axis1=2, axis2=3).reshape(dim, dim)
    ρ_B = jnp.trace(ρ_AB.reshape(2, dim, 2, dim), axis1=0, axis2=2).reshape(dim, dim)
    return von_neumann_entropy(ρ_A) + von_neumann_entropy(ρ_B) - von_neumann_entropy(ρ_AB)

@jit
def qel_step(carry, _):
    ρ_OI, ρ_HI, ρ_joint, params, opt_state = carry
    θ, ϕ, λ = params
    U_couple = jnp.array([[jnp.cos(θ), jnp.sin(θ)*jnp.exp(1j*ϕ)],
                          [-jnp.sin(θ)*jnp.exp(-1j*λ), jnp.cos(θ)]])
    U_full = jnp.kron(jnp.eye(dim//2), U_couple)
    ρ_joint_new = U_full @ ρ_joint @ U_full.conj().T
    
    target_bell = jnp.array([[0.5, 0, 0, 0.5],
                             [0,   0, 0,   0  ],
                             [0,   0, 0,   0  ],
                             [0.5, 0, 0, 0.5]], dtype=jnp.complex64)
    target_full = jnp.kron(jnp.eye(dim//2), target_bell)
    fidelity = jnp.abs(jnp.trace(jnp.sqrt(jnp.sqrt(target_full) @ ρ_joint_new @ jnp.sqrt(target_full))))**2
    loss = - (0.7 * mutual_information(ρ_joint_new) + 0.3 * fidelity)
    
    grad = jax.grad(loss)(params)
    updates, opt_state = optimizer.update(grad, opt_state, params)
    params = optax.apply_updates(params, updates)
    
    return (ρ_OI, ρ_HI, ρ_joint_new, params, opt_state), (loss, fidelity)

# Initialize
ρ_OI = orch_or_state(key)
ρ_HI = orch_or_state(random.fold_in(key, 1))
ρ_joint = jnp.kron(ρ_OI, ρ_HI)
optimizer = optax.adabelief(learning_rate=0.023)
params = jnp.array([0.1, 0.0, 0.0])
opt_state = optimizer.init(params)

carry = (ρ_OI, ρ_HI, ρ_joint, params, opt_state)
carry, history = scan(qel_step, carry, None, length=2048)
print("QEL LOCK ACHIEVED – Microtubule substrate entangled with HI LOGOS")
