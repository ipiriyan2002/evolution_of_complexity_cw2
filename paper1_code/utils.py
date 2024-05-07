import numpy as np
import math
import random
import scipy as scp
import copy
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.ticker import LinearLocator
random.seed(0)


#==============Individual class==============#
class Individual(object):
    def __init__(self, genotype, matrix_r):
        self.genotype = genotype
        self.matrix_r = matrix_r
        self.fitness = fitness(genotype, self.matrix_r)
        self.n = len(genotype) // 2

    def update_genotype(self, genotype):
        self.genotype = genotype
        self.fitness = fitness(genotype, self.matrix_r)
        self.n = len(genotype) // 2

    def update_matrix_r(self, matrix_r):
        self.matrix_r = matrix_r

    def get_i(self):
        return self.genotype[:self.n]

    def get_j(self):
        return self.genotype[self.n:]

#==============Without Crossover function==============#
def ga_without_crossover(pop_size, nuc_sites, demes, max_fitness, matrix_r, mutate_probs=None, num_elite=1, 
                         migration_rate=1,migration_probs=None, limit_generations=2000, debug=True):

    if migration_probs is None:
        migration_probs = 1/demes

    matrix_r = generate_r(nuc_sites)
    max_fitness = np.multiply(matrix_r[nuc_sites-1, nuc_sites-1], np.add(math.pow(2,nuc_sites), math.pow(2,nuc_sites)))
    
    population = generate_population(pop_size, nuc_sites, matrix_r)
    population = subdivide_population(population, demes, keep_last=False)
    
    num_generations = 0
    within_limit = True
    
    best_ind, curr_gen_fitness = max_fitness_from_population(population, contains_sub_pop=True)

    if debug:
        print("Generation {} : Best Individual: i = {}, j = {} : Best Fitness : {}".format(num_generations, np.sum(best_ind.get_i()), np.sum(best_ind.get_j()), curr_gen_fitness))
    while (curr_gen_fitness < max_fitness):
        new_population = []
        for idx, sub_pop in enumerate(population):
            n = len(sub_pop)
            #Define new population
            new_pop = []
            #Add the elite

            elites, elites_indexes = find_elite(sub_pop, num_elite)
            
            #Create a new individual for each slot left
            for _ in range(num_elite, n):
                #Fitness proportionate selection with mutation
                child = mutate(copy.deepcopy(fp_selection(sub_pop)), mutate_probs)
                #Add to new population
                new_pop.append(child)

            sub_pop = perform_replacement(sub_pop, new_pop, elites_indexes)
            sub_pop = np.append(sub_pop, elites)
            new_population.append(np.array(sub_pop))
            
            if np.random.rand() <= migration_probs:
                new_population, population = perform_migration(idx, new_population, population, migration_rate=migration_rate)
        
        population = np.array(new_population)
        num_generations += 1
        best_ind, curr_gen_fitness = max_fitness_from_population(population, contains_sub_pop=True)

        if num_generations % 10 == 0 and debug:
            print("Generation {} : Best Individual: i = {}, j = {} : Best Fitness : {}".format(num_generations, np.sum(best_ind.get_i()), np.sum(best_ind.get_j()), curr_gen_fitness))

        if num_generations > limit_generations:
            within_limit = False
            break

    print("Num generations {} | Best Individual: i = {}, j = {} | Fitness : {}/{}".format(num_generations, np.sum(best_ind.get_i()), np.sum(best_ind.get_j()), curr_gen_fitness, max_fitness))

    return num_generations, within_limit

#==============With Crossover function==============#

def ga_with_crossover(pop_size, nuc_sites, demes, max_fitness, matrix_r, mutate_probs=None, num_elite=1, 
                      migration_rate=1, migration_probs=None,limit_generations=2000, debug=True):

    if migration_probs is None:
        migration_probs = 1/demes

    matrix_r = generate_r(nuc_sites)
    max_fitness = np.multiply(matrix_r[nuc_sites-1, nuc_sites-1], np.add(math.pow(2,nuc_sites), math.pow(2,nuc_sites)))
    
    population = generate_population(pop_size, nuc_sites, matrix_r)
    population = subdivide_population(population, demes, keep_last=False)
    
    num_generations = 0
    within_limit = True
    best_ind, curr_gen_fitness = max_fitness_from_population(population, contains_sub_pop=True)

    if debug:
        print("Generation {} : Best Individual: i = {}, j = {} : Best Fitness : {}".format(num_generations, np.sum(best_ind.get_i()), np.sum(best_ind.get_j()), curr_gen_fitness))
        
    while (curr_gen_fitness < max_fitness):
        new_population = []
        for idx, sub_pop in enumerate(population):
            n = len(sub_pop)
            #Define new population
            new_pop = []

            
            elites, elites_indexes = find_elite(sub_pop, num_elite)

            #Create a new individual for each slot left
            for _ in range(num_elite, n):
                #Fitness proportionate selection with crossover and mutation
                parent_1 = copy.deepcopy(fp_selection(sub_pop))
                parent_2 = copy.deepcopy(fp_selection(sub_pop))
                child = mutate(crossover(parent_1, parent_2), mutate_probs)
                #Add to new population
                new_pop.append(child)

            sub_pop = perform_replacement(sub_pop, new_pop, elites_indexes)
            sub_pop = np.append(sub_pop, elites)
            new_population.append(np.array(sub_pop))

            if np.random.rand() < migration_probs:
                new_population, population = perform_migration(idx, new_population, population, migration_rate=migration_rate)

        population = new_population
        num_generations += 1
        best_ind, curr_gen_fitness = max_fitness_from_population(population, contains_sub_pop=True)

        if num_generations % 10 == 0 and debug:
            print("Generation {} : Best Individual: i = {}, j = {} : Best Fitness : {}".format(num_generations, np.sum(best_ind.get_i()), np.sum(best_ind.get_j()), curr_gen_fitness))   

        if num_generations > limit_generations:
            within_limit = False
            break
            
    print("Num generations {} | Best Individual: i = {}, j = {} | Fitness : {}/{}".format(num_generations, np.sum(best_ind.get_i()), np.sum(best_ind.get_j()), curr_gen_fitness, max_fitness))

    return num_generations, within_limit

#==============Utility functions==============#

def perform_replacement(sub_pop, new_pop, elite_indexes):

    sub_pop = np.delete(sub_pop, elite_indexes)
    
    for ind, sp in enumerate(sub_pop):

        if sp.fitness < new_pop[ind].fitness:
            sub_pop[ind] = new_pop[ind]

    return sub_pop

def perform_migration(new_pop_idx, new_pop, populations, migration_rate=1):
    all_pop = np.concatenate((np.array(new_pop)[:], np.array(populations)[new_pop_idx+1:]))
    
    n_subs = len(all_pop)

    random_migration_island = (new_pop_idx + np.random.randint(1, n_subs - 1)) % n_subs
    
    random_migrants = np.random.choice(all_pop[random_migration_island], migration_rate, replace=False)
    random_cur_migrants = np.random.choice(new_pop[new_pop_idx], migration_rate, replace=False)

    for migrant, cur_migrant in zip(random_migrants, random_cur_migrants):

        cur_migrant_idx = np.where(new_pop[new_pop_idx] == cur_migrant)[0]
        migrant_idx = np.where(all_pop[random_migration_island] == migrant)[0]
            
        new_pop[new_pop_idx][cur_migrant_idx] = migrant

        if random_migration_island <= new_pop_idx:
            new_pop[random_migration_island][migrant_idx] = cur_migrant
        else:
            populations[random_migration_island][migrant_idx] = cur_migrant

    return new_pop, populations

        

def max_fitness_from_population(pop, contains_sub_pop=True):
    population = np.concatenate(pop) if contains_sub_pop else pop
    
    pop_fitness = np.array([individual.fitness for individual in population])

    max_fitness_idx = np.argmax(pop_fitness)
    max_fitness_individual = population[max_fitness_idx]
    max_fitness = max_fitness_individual.fitness

    return max_fitness_individual, max_fitness


def generate_population(pop_size, nuc_sites, matrix_r):
    """
    Generate population given population size and nucleuotide site length of one gene and the fixed random epistasis
    """
    return np.array([Individual(np.random.randint(0, 2, size=2*nuc_sites), matrix_r) for _ in range(pop_size)])

def generate_r(nuc_sites):
    """
    Generate the R_ij matrix (fixed)
    """
    return np.random.uniform(0.5+1e-8, 1+1e-8, size=(nuc_sites+1, nuc_sites+1))

def fitness(genotype, matrix_r):
    """
    Calculate the fitness value of a genotype
    """
    m = int(len(genotype)//2)
    #Get the left and right genes
    left_gene, right_gene = genotype[:m], genotype[m:]

    #Get the number of 1s
    i, j = np.sum(left_gene), np.sum(right_gene)
    
    #Return the fitness value
    fitness_value = np.multiply(matrix_r[i-1, j-1], np.add(math.pow(2,i), math.pow(2,j)))

    return fitness_value

def fp_selection(population):
    """
    Fitness proportionate selection
    """
    #Get a list of all fitness
    pop_fitness = np.array([individual.fitness for individual in population], dtype=np.float64)

    #Get the sum of fitness
    sum_fitness = np.sum(pop_fitness)
    
    #Probability with respect to fitness proportion
    fitness_proportion = [np.max(fitness, 0) / sum_fitness for fitness in pop_fitness]
    
    #Random index chosen
    rand_idx = np.random.choice(len(population), p=fitness_proportion)
    #individual selected
    return population[rand_idx]

def crossover(parent_1, parent_2):
    n = int(len(parent_1.genotype)/2)
    random_pos = np.random.randint(0, n)

    left_gene = parent_1.genotype[:random_pos]
    right_gene = parent_2.genotype[random_pos:]

    new_genotype = np.concatenate((left_gene, right_gene))

    return Individual(new_genotype, parent_1.matrix_r)


def mutate_point(point, p):    

    if np.random.rand() <= p:
        return 1 - point #np.random.randint(0, 2) #
    else:
        return point
    

def mutate(individual, mutate_probs):

    if isinstance(mutate_probs, list) or isinstance(mutate_probs, np.ndarray):
        assert len(mutate_probs) == len(individual.genotype), "Length of probabilities is incosistent with genotype length"
    elif isinstance(mutate_probs, float):
        mutate_probs = [mutate_probs] * len(individual.genotype)
    else:
        raise ValueError("mutate_probs must either be a list of probabilites or a float value")
    

    genotype = individual.genotype

    mutated_genotype = np.array([mutate_point(point, p) for point, p in zip(genotype, mutate_probs)])

    individual.update_genotype(mutated_genotype)

    return individual

def find_elite(population, num_elite):
    pop_fitness = np.array([individual.fitness for individual in population])

    elite_indexes = np.argsort(pop_fitness)[-1 * num_elite:]

    return [copy.deepcopy(population[index]) for index in elite_indexes], elite_indexes

def subdivide_population(population, demes, keep_last=False):

    sub_pop = np.array_split(population, demes)

    n_inds = len(population) // demes

    if not(keep_last) and len(sub_pop[-1]) < n_inds:
        sub_pop = sub_pop[:-1]

    return sub_pop
    

#==============Printing functions==============#
def draw_r(nuc_sites, matrix_r, title=None):
    """
    Draw the R matrix or any matrix of size i,j
    """
    X = np.arange(0, nuc_sites+1, 1)
    Y = np.arange(0, nuc_sites+1, 1)
    X, Y = np.meshgrid(X, Y)

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    
    # Plot the surface.
    surf = ax.plot_surface(X, Y, matrix_r, cmap=cm.viridis_r,
                               linewidth=0, antialiased=False)  
    # Customize the z axis.
    ax.set_zlim(0, np.max(matrix_r))
    # A StrMethodFormatter is used automatically
    ax.zaxis.set_major_locator(LinearLocator(10))
    ax.zaxis.set_major_formatter('{x:.02f}')
    # Add a color bar which maps values to colors.
    fig.colorbar(surf, shrink=0.5, aspect=20)
    fig.tight_layout(pad=1)
    ax.view_init(16, -46)
    if title:
        ax.set_title(title)
    plt.show()