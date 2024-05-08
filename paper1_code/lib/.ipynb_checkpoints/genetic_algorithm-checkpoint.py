import numpy as np
import math
import random
import scipy as scp
import copy
from lib.individual import *


class GeneticAlgorithm:

    def __init__(self, pop_size, nuc_sites, demes, 
                 mutation_probs=0.005, migration_probs=0.005,
                 limit_gen=2000):
        assert pop_size % demes == 0, "Set population size to a number divisible by demes"
        
        self.pop_size=pop_size
        self.nuc_sites=nuc_sites
        self.demes=demes
        self.n_inds = self.pop_size // self.demes
        self.mutation_probs=mutation_probs
        self.migration_probs=migration_probs
        self.limit_gen=limit_gen

        self.n = int(self.nuc_sites // 2)

        self.mutate_func = np.vectorize(self.mutate)
        
    def init_population(self, matrix_r):
        return np.array([Individual(np.random.randint(0, 2, size=2*self.nuc_sites), matrix_r) for _ in range(self.pop_size)])

    def generate_r(self):
        return np.random.uniform(0.5, 1, size=(self.nuc_sites, self.nuc_sites))

    def fp_selection(self, population, probs=None, size=1):

        if probs is None:
            fitness_scores = np.array([ind.fitness for ind in population])
    
            probs = fitness_scores / np.sum(fitness_scores)
    
            probs[probs < 0] = 0

        return population[np.random.choice(len(population), p=probs, size=size, replace=True)]

    def op_crossover(self, parent_1, parent_2, matrix_r):
        random_pos = np.random.randint(0, self.n)
    
        child_1 = np.concatenate((parent_1.genotype[:random_pos], parent_2.genotype[random_pos:]))
        child_2 = np.concatenate((parent_2.genotype[:random_pos], parent_1.genotype[random_pos:]))
    
        return Individual(child_1, matrix_r), Individual(child_2, matrix_r)

    def mutate(self, point):

        if np.random.rand() < self.mutation_probs:
            return 1 - point #np.random.randint(0, 2)
        else:
            return point
        
    def mutate_ind(self, individual, shuffle=False):
        
        genotype = self.mutate_func(individual.genotype)
        individual.update_genotype(genotype, shuffle)

        return individual

    def get_fitness_array(self, population):

        return np.array([ind.fitness for ind in population])

    def migration(self, population):

        for idx, deme in enumerate(population):

            #Choose a random deme to migrate to
            random_migration_island = (idx + np.random.randint(1, self.demes - 1)) % self.demes

            #Grab random migrants from both demes
            random_migrants_idx = np.random.choice(self.n_inds, 1, replace=False)
            random_cur_migrants_idx = np.random.choice(self.n_inds, 1, replace=False)

            cur_migrant = deme[random_cur_migrants_idx]

            #Swap migrants
            deme[random_cur_migrants_idx] = population[random_migration_island][random_migrants_idx]
            population[random_migration_island][random_migrants_idx] = cur_migrant

        return np.array(population)

    def get_max_fitness(self, population):

        pop = np.array(population).flatten()
        pop_fitness = self.get_fitness_array(pop)
        max_idx = np.argmax(pop_fitness)
        max_ind = pop[max_idx]

        return max_ind, max_ind.fitness

        
    
    def crossover_run(self, debug=False, shuffle=False):
        matrix_r = self.generate_r()
        max_fitness = matrix_r[self.nuc_sites-1, self.nuc_sites-1] * (np.float64(2)**self.nuc_sites + np.float64(2)**self.nuc_sites)

        population = self.init_population(matrix_r)
        population = np.array_split(population, self.demes)
            
        for gen in range(self.limit_gen):

            for idx, deme in enumerate(population):

                #Get the fitness array for this deme
                fitness_arr = self.get_fitness_array(deme)
                #Calculate fitness for fitness proportionate selection
                probs = fitness_arr / np.sum(fitness_arr)

                #Get the elite index
                elite_index = np.argsort(fitness_arr)[-1]
                elite_ind = deme[elite_index]

                new_deme = []
                
                for _ in range(0, len(deme), 2):
                    parents = self.fp_selection(deme, probs=probs, size=2)
                    child_1, child_2 = self.op_crossover(parents[0], parents[1], matrix_r)
                    child_1 = self.mutate_ind(child_1, shuffle)
                    child_2 = self.mutate_ind(child_1, shuffle)

                    new_deme.append(child_1)
                    new_deme.append(child_2)
                
                new_deme = np.array(new_deme)
                new_deme_fitness = self.get_fitness_array(new_deme)
                elite_replace_pos = np.argsort(new_deme_fitness)[0]
                new_deme[elite_replace_pos] = elite_ind
                
                population[idx] = new_deme

            if np.random.rand() <= self.mutation_probs:
                population = self.migration(population)

            #Get maximum fitness
            max_cur_ind, max_cur_fitness = self.get_max_fitness(population)

            if debug:
                print("Generation {} | best_i = {}, best_j = {} | max_fitness = {:.2f}/{:.2f}".format(
                    gen+1, max_cur_ind.get_i(), max_cur_ind.get_j(), max_cur_fitness, max_fitness
                ))

            if max_cur_fitness >= max_fitness:
                break
            
        return gen+1, max_cur_ind, max_cur_fitness, max_fitness
        
    def non_crossover_run(self, debug=False, shuffle=False):
        matrix_r = self.generate_r()
        max_fitness = matrix_r[self.nuc_sites-1, self.nuc_sites-1] * (np.float64(2)**self.nuc_sites + np.float64(2)**self.nuc_sites)

        population = self.init_population(matrix_r)
        population = np.array_split(population, self.demes)
            
        for gen in range(self.limit_gen):

            for idx, deme in enumerate(population):

                #Get the fitness array for this deme
                fitness_arr = self.get_fitness_array(deme)
                #Calculate fitness for fitness proportionate selection
                probs = fitness_arr / np.sum(fitness_arr)

                #Get the elite index
                elite_index = np.argsort(fitness_arr)[-1]
                elite_ind = copy.deepcopy(deme[elite_index])

                new_deme = []
                
                for _ in range(1, len(deme)):
                    child = copy.copy(self.fp_selection(deme, probs=probs)[0])
                    child = self.mutate_ind(child, shuffle)

                    new_deme.append(child)

                new_deme.append(elite_ind)

                population[idx] = np.array(new_deme)

            if np.random.rand() <= self.mutation_probs:
                population = self.migration(population)

            #Get maximum fitness
            max_cur_ind, max_cur_fitness = self.get_max_fitness(population)

            if debug:
                print("Generation {} | best_i = {}, best_j = {} | max_fitness = {:.2f}/{:.2f}".format(
                    gen+1, max_cur_ind.get_i(), max_cur_ind.get_j(), max_cur_fitness, max_fitness
                ))

            if max_cur_fitness >= max_fitness:
                break
            
        return gen+1, max_cur_ind, max_cur_fitness, max_fitness

        